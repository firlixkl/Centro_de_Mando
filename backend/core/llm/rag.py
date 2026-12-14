"""RAG (Retrieval-Augmented Generation): darle al modelo documentos para consultar.

Cómo funciona, paso a paso:
1. Los documentos del proyecto (`proyectos/<p>/conocimiento/*.md|.txt`) se
   trocean en fragmentos de unos cientos de palabras.
2. Un modelo de embeddings (distinto del que responde) convierte cada fragmento
   en un vector: una lista de ~1.000 números que resume su significado.
3. Los vectores se guardan en `data/rag/` (el «almacén vectorial»).
4. En cada pregunta se calcula su vector y se buscan los fragmentos más
   cercanos (similitud coseno: 1 = mismo significado, 0 = nada que ver).
5. Los mejores se ponen delante de la pregunta, como notas de apoyo, y el modelo responde con sus palabras.

Los pesos del modelo no cambian: solo recibe texto extra. El almacén es un
fichero de numpy; para miles de fragmentos, buscar por fuerza bruta va de sobra.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..errors import CoreError
from .ollama import Ollama

DOCS_DIR = "conocimiento"
EXTENSIONS = (".md", ".txt")
MAX_DOC_BYTES = 2 * 1024 * 1024
CHUNK_CHARS = 900
OVERLAP_CHARS = 150
BATCH = 32
CHUNKER_VERSION = 2   # súbelo si cambia la forma de trocear: obliga a reindexar todo
# Qwen3-Embedding rinde mejor si la pregunta lleva una instrucción delante
# (los fragmentos se guardan tal cual).
QUERY_PREFIX = "Instruct: Given a question, retrieve passages that answer it\nQuery: "


# ------------------------------------------------------------------ documentos
def docs_dir(project_dir: Path) -> Path:
    return Path(project_dir) / DOCS_DIR


def safe_name(name: str) -> str:
    """Nombre de fichero seguro (sin rutas) y con extensión admitida."""
    base = Path(name).name.strip()
    stem, ext = Path(base).stem, Path(base).suffix.lower()
    stem = re.sub(r"[^\w\-. ]+", "", stem, flags=re.UNICODE).strip(" .")[:80]
    if not stem or ext not in EXTENSIONS:
        raise CoreError("invalid_doc", f"Only {', '.join(EXTENSIONS)} files are accepted")
    return f"{stem}{ext}"


def list_docs(project_dir: Path) -> list[Path]:
    folder = docs_dir(project_dir)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def save_doc(project_dir: Path, name: str, content: bytes) -> str:
    fname = safe_name(name)
    if len(content) > MAX_DOC_BYTES:
        raise CoreError("invalid_doc", "The document is larger than 2 MB")
    try:
        content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CoreError("invalid_doc", "The document must be UTF-8 text") from exc
    folder = docs_dir(project_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / fname).write_bytes(content)
    return fname


def delete_doc(project_dir: Path, name: str) -> None:
    path = docs_dir(project_dir) / safe_name(name)
    if not path.is_file():
        raise CoreError("doc_not_found", f"Document {name} not found", status=404)
    path.unlink()


# --------------------------------------------------------------------- trocear
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?")   # imágenes markdown: no aportan al texto
LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|/)[^)]*\)")      # [texto](url) -> texto: las URL meten ruido


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[dict]:
    """Trocea por párrafos sin pasarse de `size` caracteres. Cada trozo lleva
    la ruta de títulos de su sección («A05 – Configuración › Lista de CWEs»)
    para no perder el contexto, y se solapa un poco con el anterior para no
    cortar ideas por la mitad."""
    chunks: list[dict] = []
    heading = ""
    path: list[tuple[int, str]] = []     # (nivel, título) de los # abiertos
    current = ""
    text = LINK_RE.sub(r"\1", IMAGE_RE.sub("", text))

    def flush():
        nonlocal current
        body = current.strip()
        if body:
            chunks.append({"heading": heading, "text": body})
            current = body[-overlap:] if overlap and len(body) > overlap else ""

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        m = re.match(r"^(#{1,6})\s+(.+)", para)
        if m and "\n" not in para:
            flush()
            current = ""
            level = len(m.group(1))
            path = [(lv, t) for lv, t in path if lv < level] + [(level, m.group(2).strip())]
            heading = " › ".join(t for _, t in path)
            continue
        while len(para) > size:            # párrafo enorme: se corta por frases o a lo bruto
            cut = para.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            if current:
                flush()
            current += para[:cut]
            flush()
            para = para[cut:].strip()
        if len(current) + len(para) + 2 > size:
            flush()
        current = f"{current}\n\n{para}" if current else para
    flush()
    return chunks


# ---------------------------------------------------------------------- índice
def _store(data_dir: Path) -> Path:
    return Path(data_dir) / "rag"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# El índice son dos ficheros (vectores y metadatos) que deben ir siempre a la par:
# se leen y se escriben bajo este candado para que un chat que pregunta mientras
# se reindexa no lea los vectores nuevos con los metadatos viejos.
_INDEX_LOCK = threading.Lock()


def load_index(data_dir: Path) -> tuple[dict | None, np.ndarray | None]:
    folder = _store(data_dir)
    meta_p, vec_p = folder / "index.json", folder / "vectors.npy"
    with _INDEX_LOCK:
        if not meta_p.is_file() or not vec_p.is_file():
            return None, None
        meta, vecs = json.loads(meta_p.read_text(encoding="utf-8")), np.load(vec_p)
    if vecs.ndim != 2 or len(meta.get("chunks", [])) != vecs.shape[0]:
        return None, None   # ficheros que no casan (p. ej. una escritura cortada): hay que reindexar
    return meta, vecs


def _save_index(data_dir: Path, meta: dict, mat: np.ndarray) -> None:
    """Escribe en ficheros temporales y los cambia de golpe (os.replace es atómico):
    si el programa se corta a mitad, queda el índice anterior entero."""
    folder = _store(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    tmp_vec, tmp_meta = folder / "vectors.tmp.npy", folder / "index.tmp.json"
    np.save(tmp_vec, mat)
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    with _INDEX_LOCK:
        os.replace(tmp_vec, folder / "vectors.npy")
        os.replace(tmp_meta, folder / "index.json")


def status(project_dir: Path, data_dir: Path) -> dict:
    meta, vecs = load_index(data_dir)
    current = bool(meta) and meta.get("chunker") == CHUNKER_VERSION
    indexed = (meta or {}).get("docs", {}) if current else {}
    docs = []
    for p in list_docs(project_dir):
        info = indexed.get(p.name)
        docs.append({"name": p.name, "bytes": p.stat().st_size,
                     "chunks": info["chunks"] if info else 0,
                     "state": "indexed" if info and info["sha"] == _sha(p) else
                              ("stale" if info else "new")})
    removed = [n for n in indexed if not (docs_dir(project_dir) / n).is_file()]
    return {"docs": docs, "removed": removed,
            "chunks": len((meta or {}).get("chunks", [])),
            "dimensions": int(vecs.shape[1]) if vecs is not None and vecs.size else None,
            "embed_model": (meta or {}).get("embed_model"), "built_at": (meta or {}).get("built_at"),
            "up_to_date": current and not removed and all(d["state"] == "indexed" for d in docs)}


def build_index(client: Ollama, embed_model: str, project_dir: Path, data_dir: Path,
                on_progress: Callable[[int, int, str], None] = lambda d, t, c: None,
                should_stop: Callable[[], bool] = lambda: False) -> dict:
    """(Re)construye el índice. Los documentos que no han cambiado reutilizan
    sus vectores; solo se calcula lo nuevo."""
    old_meta, old_vecs = load_index(data_dir)
    reuse = (old_meta is not None and old_meta.get("embed_model") == embed_model
             and old_meta.get("chunker") == CHUNKER_VERSION)
    old_by_doc: dict[str, list[int]] = {}
    if reuse:
        for i, c in enumerate(old_meta["chunks"]):
            old_by_doc.setdefault(c["doc"], []).append(i)

    chunks, vectors, docs_meta, pending = [], [], {}, []
    for path in list_docs(project_dir):
        sha = _sha(path)
        prev = old_meta["docs"].get(path.name) if reuse else None
        if prev and prev["sha"] == sha:
            for i in old_by_doc.get(path.name, []):
                chunks.append(old_meta["chunks"][i])
                vectors.append(old_vecs[i])
            docs_meta[path.name] = prev
            continue
        pieces = chunk_text(path.read_text(encoding="utf-8", errors="replace"))
        for n, c in enumerate(pieces):
            pending.append((len(chunks), c["heading"], c["text"]))
            chunks.append({"doc": path.name, "n": n, "heading": c["heading"], "text": c["text"]})
            vectors.append(None)
        docs_meta[path.name] = {"sha": sha, "chunks": len(pieces)}

    total = len(pending)
    for start in range(0, total, BATCH):
        if should_stop():
            raise CoreError("cancelled", "Indexing cancelled")
        batch = pending[start:start + BATCH]
        on_progress(start, total, chunks[batch[0][0]]["doc"])
        embs = client.embed(embed_model, [f"{h}\n{t}" if h else t for _, h, t in batch])
        for (idx, _, _), e in zip(batch, embs):
            vectors[idx] = e

    mat = np.asarray(vectors, dtype=np.float32) if vectors else np.zeros((0, 0), np.float32)
    if mat.size:
        mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12   # normalizar: coseno = producto
    meta = {"embed_model": embed_model, "chunker": CHUNKER_VERSION,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "docs": docs_meta, "chunks": chunks}
    _save_index(data_dir, meta, mat)
    # «questions» lo usa el lanzador de trabajos en segundo plano para el progreso final.
    return {"questions": len(chunks), "chunks": len(chunks), "embedded": total, "docs": len(docs_meta)}


WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-]*[a-z0-9]|[a-z0-9]")


def _words(text: str) -> list[str]:
    import unicodedata
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [w for w in WORD_RE.findall(plain) if len(w) > 2 or w.isdigit()]


def bm25(query: str, texts: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Búsqueda clásica por palabras (la de los buscadores de toda la vida).

    Puntúa más los fragmentos que contienen las palabras exactas de la pregunta,
    sobre todo si son raras en el resto («CWE-611», «relleno»). Complementa a
    los embeddings, que entienden el sentido pero a veces pierden términos exactos."""
    docs = [_words(t) for t in texts]
    n = len(docs)
    if not n:
        return np.zeros(0)
    avg = sum(map(len, docs)) / n or 1.0
    df: dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    scores = np.zeros(n)
    for w in set(_words(query)):
        if w not in df:
            continue
        idf = np.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
        for i, d in enumerate(docs):
            tf = d.count(w)
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
    return scores


def search(client: Ollama, embed_model: str, data_dir: Path, query: str,
           k: int = 4, min_score: float = 0.0, hybrid: bool = True) -> list[dict]:
    """Los `k` fragmentos más útiles para la pregunta.

    - `score`: parecido de significado (coseno de los embeddings, de 0 a 1).
    - `keyword`: puntuación por palabras exactas (BM25), si la búsqueda es híbrida.
    Con búsqueda híbrida se mezclan los dos rankings (Reciprocal Rank Fusion:
    cada lista aporta 1/(60 + puesto)) y un fragmento entra si su significado
    supera `min_score` o si es de los 3 mejores por palabras exactas."""
    meta, vecs = load_index(data_dir)
    if meta is None or vecs is None or not vecs.size:
        return []
    if meta.get("embed_model") != embed_model:
        raise CoreError("rag_model_mismatch",
                        f"The index was built with {meta.get('embed_model')}; reindex with {embed_model}")
    q = np.asarray(client.embed(embed_model, [QUERY_PREFIX + query])[0], dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-12
    scores = vecs @ q
    if not hybrid:
        order = np.argsort(-scores)[:k]
        return [{**meta["chunks"][i], "score": round(float(scores[i]), 4)}
                for i in order if scores[i] >= min_score]
    texts = [f"{c.get('heading', '')}\n{c['text']}" for c in meta["chunks"]]
    kw = bm25(query, texts)
    sem_rank = {int(i): r for r, i in enumerate(np.argsort(-scores))}
    kw_order = [int(i) for i in np.argsort(-kw) if kw[i] > 0]
    kw_rank = {i: r for r, i in enumerate(kw_order)}
    fused = {i: 1 / (60 + sem_rank[i]) + (1 / (60 + kw_rank[i]) if i in kw_rank else 0)
             for i in range(len(scores))}
    out = []
    for i in sorted(fused, key=fused.get, reverse=True):
        if scores[i] >= min_score or kw_rank.get(i, 99) < 3:
            out.append({**meta["chunks"][i], "score": round(float(scores[i]), 4),
                        "keyword": round(float(kw[i]), 2)})
        if len(out) >= k:
            break
    return out


def with_context(question: str, fragments: list[dict]) -> str:
    """La pregunta del usuario con los fragmentos encontrados delante.

    Van en el mensaje del usuario y no en el prompt de sistema: los modelos
    pequeños (y los que no tienen rol de sistema, como Gemma) tratan un prompt de
    sistema lleno de documentación como si su tarea fuera recitarla. Así reciben
    las notas como material de apoyo, la instrucción justo antes de la pregunta y
    la pregunta al final, que es lo que mejor recuerdan."""
    if not fragments:
        return question
    notes = "\n\n".join(
        f"[{i}] ({f['doc']}{' · ' + f['heading'] if f.get('heading') else ''})\n{f['text']}"
        for i, f in enumerate(fragments, 1))
    return ("Notas de consulta (pueden servir o no):\n\n" + notes + "\n\n---\n"
            "Responde a la pregunta de abajo con tus propias palabras, como se lo explicarías a un "
            "compañero. Usa las notas solo como apoyo para acertar: no las copies, no las resumas y no "
            "hables de ellas. Si no sirven para esta pregunta, ignóralas. Responde en el idioma de la "
            "pregunta.\n\nPregunta: " + question)

"""RAG con un Ollama falso: trocear, indexar, buscar y usarlo al responder."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core import CoreError
from core.llm import LLMConfig, inference, rag
from fake_ollama import fake_client

DOC_NMAP = """# Reconocimiento con nmap

Para ver las versiones de los servicios se usa nmap con la opción -sV.

Para escanear todos los puertos TCP se usa -p- y conviene subir la velocidad con -T4.
"""
DOC_INFORME = """# Informe

Cada hallazgo del informe lleva descripción, evidencia, impacto, severidad CVSS y recomendación.
"""


def test_chunk_text_keeps_headings_and_size():
    text = "# Título A\n\n" + "\n\n".join(f"Párrafo {i} " + "palabra " * 40 for i in range(10)) + \
           "\n\n## Título B\n\nFinal corto."
    chunks = rag.chunk_text(text, size=500, overlap=50)
    assert all(len(c["text"]) <= 560 for c in chunks)
    assert chunks[0]["heading"] == "Título A" and chunks[-1]["heading"] == "Título A › Título B"
    assert chunks[-1]["text"] == "Final corto."
    big = rag.chunk_text("x" * 2000, size=500, overlap=0)
    assert len(big) == 4


def test_safe_names():
    assert rag.safe_name("../../etc/passwd.md") == "passwd.md"
    assert rag.safe_name("Guía nmap.MD") == "Guía nmap.md"
    for bad in ("script.py", "nada", ".md", "a.pdf"):
        with pytest.raises(CoreError):
            rag.safe_name(bad)


def test_index_search_and_incremental(tmp_path):
    proj, data = tmp_path / "p", tmp_path / "d"
    rag.save_doc(proj, "nmap.md", DOC_NMAP.encode())
    rag.save_doc(proj, "informe.md", DOC_INFORME.encode())
    st = rag.status(proj, data)
    assert {d["state"] for d in st["docs"]} == {"new"} and not st["up_to_date"]

    c = fake_client()
    out = rag.build_index(c, "qwen3-embedding:0.6b", proj, data)
    assert out["embedded"] == out["chunks"] >= 2
    st = rag.status(proj, data)
    assert st["up_to_date"] and st["dimensions"] == 64

    hits = rag.search(c, "qwen3-embedding:0.6b", data, "¿qué opción de nmap muestra las versiones?", k=1)
    assert hits[0]["doc"] == "nmap.md" and 0 < hits[0]["score"] <= 1
    hits = rag.search(c, "qwen3-embedding:0.6b", data, "severidad CVSS del informe", k=1)
    assert hits[0]["doc"] == "informe.md"

    # Solo se recalcula lo que cambia.
    (proj / "conocimiento" / "informe.md").write_text(DOC_INFORME + "\nAñadido.", encoding="utf-8")
    assert rag.status(proj, data)["docs"][0]["state"] == "stale"
    again = rag.build_index(c, "qwen3-embedding:0.6b", proj, data)
    assert again["embedded"] == 1

    rag.delete_doc(proj, "informe.md")
    assert rag.status(proj, data)["removed"] == ["informe.md"]
    with pytest.raises(CoreError) as e:
        rag.search(c, "otro-modelo", data, "x")
    assert e.value.code == "rag_model_mismatch"


def test_chat_uses_fragments_only_when_enabled(tmp_path):
    proj, data = tmp_path / "p", tmp_path / "d"
    rag.save_doc(proj, "nmap.md", DOC_NMAP.encode())
    c = fake_client()
    rag.build_index(c, "qwen3-embedding:0.6b", proj, data)
    retrieve = lambda q: rag.search(c, "qwen3-embedding:0.6b", data, q, 2)  # noqa: E731
    msg = [{"role": "user", "content": "versiones de servicios con nmap"}]

    off = list(inference.chat(c, LLMConfig(), msg, gpu=lambda: None, retrieve=retrieve))
    assert not any(e["type"] == "rag" for e in off)

    on = list(inference.chat(c, LLMConfig(rag_enabled=True), msg, gpu=lambda: None, retrieve=retrieve))
    rag_ev = next(e for e in on if e["type"] == "rag")
    prompt = next(e for e in on if e["type"] == "prompt")
    assert rag_ev["fragments"][0]["doc"] == "nmap.md"
    last = prompt["messages"][-1]
    # Las notas van en la pregunta (no en el sistema) y la pregunta queda al final.
    assert last["role"] == "user" and "-sV" in last["content"] and "[1]" in last["content"]
    assert last["content"].endswith("Pregunta: versiones de servicios con nmap")
    assert "Documentación" not in prompt["messages"][0]["content"]


def test_rag_api_end_to_end(tmp_path):
    client = TestClient(create_app(tmp_path / "data", ollama=fake_client()))
    client.post("/api/projects", json={"name": "Pentest", "kind": "llm"})
    assert (tmp_path / "proyectos/pentest/conocimiento").is_dir()

    up = client.post("/api/projects/pentest/rag/docs", files={"file": ("nmap.md", DOC_NMAP.encode())})
    assert up.status_code == 200 and up.json()["name"] == "nmap.md"
    bad = client.post("/api/projects/pentest/rag/docs", files={"file": ("x.exe", b"MZ")})
    assert bad.status_code == 400 and bad.json()["code"] == "invalid_doc"

    assert client.post("/api/projects/pentest/rag/index").status_code == 200
    for _ in range(100):
        st = client.get("/api/projects/pentest/rag/index/status").json()
        if st["state"] != "running":
            break
        time.sleep(0.02)
    assert st["state"] == "done", st
    assert client.get("/api/projects/pentest/rag").json()["up_to_date"]

    hits = client.post("/api/projects/pentest/rag/search", json={"query": "nmap versiones"}).json()
    assert hits and hits[0]["doc"] == "nmap.md"

    cfg = client.get("/api/projects/pentest/llm/config").json()
    client.put("/api/projects/pentest/llm/config", json={**cfg, "rag_enabled": True, "rag_min_score": 0.0})
    res = client.post("/api/projects/pentest/llm/chat", json={"messages": [{"role": "user", "content": "nmap versiones"}]})
    events = [json.loads(line[6:]) for line in res.text.splitlines() if line.startswith("data: ")]
    assert any(e["type"] == "rag" and e["fragments"] for e in events)
    assert client.delete("/api/projects/pentest/rag/docs/nmap.md").json()["ok"]


def test_markdown_images_are_dropped():
    chunks = rag.chunk_text('# A03:2021 – Inyección ![icon](assets/x.png){: style="h"}\n\nTexto ![i](a.png) final.')
    assert chunks[0]["heading"] == "A03:2021 – Inyección" and "png" not in chunks[0]["text"]


def test_links_keep_only_their_text_and_heading_path():
    md = "# A05:2021 – Configuración\n\n## Lista de CWEs\n\n[CWE-611 XXE](https://cwe.mitre.org/611.html)\n\n# Otro\n\nfin"
    chunks = rag.chunk_text(md)
    assert chunks[0]["heading"] == "A05:2021 – Configuración › Lista de CWEs"
    assert chunks[0]["text"] == "CWE-611 XXE" and chunks[1]["heading"] == "Otro"


def test_chunker_change_forces_full_reindex(tmp_path, monkeypatch):
    proj, data = tmp_path / "p", tmp_path / "d"
    rag.save_doc(proj, "nmap.md", DOC_NMAP.encode())
    c = fake_client()
    first = rag.build_index(c, "qwen3-embedding:0.6b", proj, data)
    assert rag.build_index(c, "qwen3-embedding:0.6b", proj, data)["embedded"] == 0
    monkeypatch.setattr(rag, "CHUNKER_VERSION", rag.CHUNKER_VERSION + 1)
    assert not rag.status(proj, data)["up_to_date"]
    assert rag.build_index(c, "qwen3-embedding:0.6b", proj, data)["embedded"] == first["chunks"]


def test_bm25_prefers_rare_exact_terms():
    texts = ["El escaneo de puertos con nmap", "Lista: CWE-611 entidades XML externas", "Texto sobre puertos y nmap otra vez"]
    sc = rag.bm25("¿Qué es la CWE-611?", texts)
    assert sc.argmax() == 1 and sc[0] == 0
    assert rag.bm25("nada que ver", texts).sum() == 0


def test_hybrid_search_rescues_exact_terms(tmp_path):
    proj, data = tmp_path / "p", tmp_path / "d"
    rag.save_doc(proj, "a.md", b"# General\n\nTexto largo sobre seguridad web, aplicaciones y servidores.")
    rag.save_doc(proj, "b.md", b"# Lista\n\nCWE-611 referencia.")
    c = fake_client()
    rag.build_index(c, "qwen3-embedding:0.6b", proj, data)
    hits = rag.search(c, "qwen3-embedding:0.6b", data, "seguridad web CWE-611", k=2, min_score=0.99, hybrid=True)
    assert any(h["doc"] == "b.md" for h in hits) and "keyword" in hits[0]
    assert rag.search(c, "qwen3-embedding:0.6b", data, "seguridad web CWE-611", k=2, min_score=0.99,
                      hybrid=False) == []


def test_mismatched_index_files_are_ignored(tmp_path):
    """Si vectores y metadatos no casan (escritura cortada), no se busca con ellos."""
    import numpy as np
    folder = tmp_path / "rag"
    folder.mkdir()
    (folder / "index.json").write_text(json.dumps({"embed_model": "e", "chunks": [{"doc": "a", "text": "x"}]}),
                                       encoding="utf-8")
    np.save(folder / "vectors.npy", np.zeros((3, 4), np.float32))
    assert rag.load_index(tmp_path) == (None, None)
    assert rag.search(fake_client(), "e", tmp_path, "hola") == []

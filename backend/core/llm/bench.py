"""Banco de preguntas: un examen fijo para medir al modelo y comparar versiones.

Cada línea de `pruebas/preguntas.jsonl` es una pregunta. Solo `question` es
obligatorio; el resto dice cómo se corrige:

    {"id": "versiones", "category": "reconocimiento",
     "question": "¿Cómo veo la versión de los servicios de 10.0.0.5?",
     "expect":  ["version", "puerto|port"],  # palabras que deberían aparecer (| = vale cualquiera)
     "command": ["^nmap\\b", "-sV"],          # el comando propuesto debe cumplir TODAS
     "forbid":  ["10\\.0\\.0\\.0/24"]}          # si aparece algo así, la pregunta vale 0

Cómo se calcula la nota de una pregunta (de 0 a 1):
- palabras: fracción de `expect` que aparecen (sin mayúsculas ni tildes);
- comando: 1 si algún comando de la respuesta (lo que va entre `comillas
  invertidas` o en un bloque de código) cumple todas las expresiones de
  `command`, 0 si no;
- la nota es la media de las partes que tenga la pregunta;
- `forbid` es una falta grave: si aparece, la nota es 0 (p. ej. salirse del alcance).

No sustituye a leer las respuestas, pero da un número objetivo para ver si un
cambio (de modelo, de prompt, RAG...) mejora o empeora. Cada pasada se guarda
en `data/banco/` con la nota por categoría.
"""

from __future__ import annotations

import json
import re
import unicodedata
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from ..errors import CoreError
from .config import LLMConfig
from .inference import complete
from .ollama import Ollama


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


DEFAULT_SET = "preguntas"


def list_sets(project_dir: Path) -> list[str]:
    """Bancos disponibles: cada `pruebas/<nombre>.jsonl` es uno."""
    folder = Path(project_dir) / "pruebas"
    if not folder.is_dir():
        return []
    names = sorted(p.stem for p in folder.glob("*.jsonl"))
    return sorted(names, key=lambda n: n != DEFAULT_SET)   # el principal, primero


def load_questions(project_dir: Path, name: str = DEFAULT_SET) -> list[dict]:
    if not re.fullmatch(r"[\w\-]+", name or ""):
        raise CoreError("invalid_bench", f"Invalid bench name: {name!r}")
    path = Path(project_dir) / "pruebas" / f"{name}.jsonl"
    if not path.is_file():
        if name != DEFAULT_SET:
            raise CoreError("invalid_bench", f"There is no bench called {name}", status=404)
        return []
    questions = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CoreError("invalid_bench", f"Line {n} of preguntas.jsonl is not valid JSON") from exc
        if not isinstance(q.get("question"), str):
            raise CoreError("invalid_bench", f"Line {n} of preguntas.jsonl has no question")
        for key in ("command", "forbid"):
            for pattern in q.get(key, []):
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise CoreError("invalid_bench",
                                    f"Line {n} of preguntas.jsonl: bad regex in {key}: {pattern}") from exc
        questions.append({"id": str(q.get("id", n)), "question": q["question"],
                          "category": str(q.get("category", "general")),
                          "expect": [str(w) for w in q.get("expect", [])],
                          "command": [str(p) for p in q.get("command", [])],
                          "forbid": [str(p) for p in q.get("forbid", [])]})
    return questions


def extract_commands(answer: str) -> list[str]:
    """Comandos propuestos: líneas de bloques de código y texto entre `...`."""
    cmds = []
    for block in re.findall(r"```[^\n]*\n(.*?)```", answer, re.S):
        cmds += [line.strip().lstrip("$# ").strip() for line in block.splitlines() if line.strip()]
    rest = re.sub(r"```.*?```", " ", answer, flags=re.S)
    cmds += [c.strip().lstrip("$# ").strip() for c in re.findall(r"`([^`\n]+)`", rest)]
    return [c for c in cmds if c]


def grade(answer: str, q: dict) -> dict:
    """Corrige una respuesta. Devuelve la nota y el detalle de cada parte."""
    parts: dict[str, float] = {}
    kw_score, missing = score(answer, q.get("expect", []))
    if kw_score is not None:
        parts["keywords"] = kw_score
    matched = None
    if q.get("command"):
        pats = [re.compile(p, re.I) for p in q["command"]]
        matched = next((c for c in extract_commands(answer) if all(p.search(c) for p in pats)), None)
        parts["command"] = 1.0 if matched else 0.0
    forbidden = [p for p in q.get("forbid", []) if re.search(p, answer, re.I)]
    total = round(sum(parts.values()) / len(parts), 3) if parts else None
    if forbidden:
        total = 0.0
    return {"score": total, "parts": parts, "missing": missing, "matched_command": matched,
            "forbidden": forbidden}


def score(answer: str, expect: list[str]) -> tuple[float | None, list[str]]:
    """Nota de 0 a 1 y palabras esperadas que faltan. Sin palabras: sin nota."""
    if not expect:
        return None, []
    plain = _plain(answer)
    missing = [w for w in expect if not any(_plain(alt) in plain for alt in w.split("|"))]
    return round(1 - len(missing) / len(expect), 3), missing


def by_category(results: list[dict]) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for r in results:
        if r.get("score") is not None:
            groups.setdefault(r.get("category", "general"), []).append(r["score"])
    return {k: round(sum(v) / len(v), 3) for k, v in sorted(groups.items())}


def run(client: Ollama, cfg: LLMConfig, project_dir: Path, data_dir: Path,
        on_progress: Callable[[int, int, str], None] = lambda done, total, q: None,
        should_stop: Callable[[], bool] = lambda: False,
        retrieve: Callable[[str], list[dict]] | None = None, set_name: str = DEFAULT_SET) -> dict:
    questions = load_questions(project_dir, set_name)
    if not questions:
        raise CoreError("invalid_bench", f"pruebas/{set_name}.jsonl has no questions")
    results = []
    for i, q in enumerate(questions):
        if should_stop():
            raise CoreError("cancelled", "Bench cancelled")
        on_progress(i, len(questions), q["question"])
        out = complete(client, cfg, q["question"], should_stop, retrieve)
        g = grade(out["answer"], q)
        results.append({**q, "answer": out["answer"], **g,
                        "tokens_per_second": out["stats"].get("tokens_per_second"),
                        "output_tokens": out["stats"].get("output_tokens"),
                        "total_ms": out["stats"].get("total_ms"),
                        "done_reason": out["stats"].get("done_reason"), "rag": out["rag"]})
    scored = [r["score"] for r in results if r["score"] is not None]
    speeds = [r["tokens_per_second"] for r in results if r["tokens_per_second"]]
    summary = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "set": set_name,
        "questions": len(results),
        "mean_score": round(sum(scored) / len(scored), 3) if scored else None,
        "by_category": by_category(results),
        "mean_tokens_per_second": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "results": results,
    }
    out_dir = Path(data_dir) / "banco"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = summary["at"].replace(":", "-")
    (out_dir / f"{stamp}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    return summary


def past_runs(data_dir: Path, limit: int = 60) -> list[dict]:
    """Pasadas anteriores, de la más reciente a la más antigua (sin las respuestas)."""
    folder = Path(data_dir) / "banco"
    if not folder.is_dir():
        return []
    runs = []
    for f in sorted(folder.glob("*.json"), reverse=True)[:limit]:
        d = json.loads(f.read_text(encoding="utf-8"))
        runs.append({k: d[k] for k in ("at", "config", "questions", "mean_score",
                                       "mean_tokens_per_second")}
                    | {"results": d["results"], "by_category": d.get("by_category") or by_category(d["results"]),
                       "file": f.name, "set": d.get("set", DEFAULT_SET)})
    return runs


class BenchRunner:
    """Pasa el banco en segundo plano, un proyecto cada vez.

    Puede tardar minutos, así que no se hace dentro de una petición HTTP (el
    navegador acabaría cortándola): la interfaz lo lanza y pregunta cómo va."""

    def __init__(self) -> None:
        self._state: dict[str, dict] = {}
        self._stop: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def status(self, slug: str) -> dict:
        with self._lock:
            return dict(self._state.get(slug, {"state": "idle"}))

    def _set(self, slug: str, **kw) -> None:
        with self._lock:
            self._state[slug] = {**self._state.get(slug, {}), **kw}

    def start(self, slug: str, job: Callable[..., dict]) -> dict:
        with self._lock:
            if self._state.get(slug, {}).get("state") == "running":
                raise CoreError("bench_running", "The bench is already running", status=409)
            stop = self._stop[slug] = threading.Event()
            self._state[slug] = {"state": "running", "done": 0, "total": 0, "current": None,
                                 "result": None, "error": None}

        def work() -> None:
            try:
                result = job(on_progress=lambda d, t, q: self._set(slug, done=d, total=t, current=q),
                             should_stop=stop.is_set)
                self._set(slug, state="done", done=result["questions"], current=None, result=result)
            except CoreError as exc:
                state = "cancelled" if exc.code == "cancelled" else "failed"
                self._set(slug, state=state, current=None, error={"code": exc.code, "message": exc.message})
            except Exception as exc:  # que se vea en la interfaz en vez de perderse
                self._set(slug, state="failed", current=None,
                          error={"code": "unexpected", "message": repr(exc)})

        threading.Thread(target=work, name=f"bench-{slug}", daemon=True).start()
        return self.status(slug)

    def cancel(self, slug: str) -> dict:
        if slug in self._stop:
            self._stop[slug].set()
        return self.status(slug)

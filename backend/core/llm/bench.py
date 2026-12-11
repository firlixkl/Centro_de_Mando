"""Banco de preguntas: un examen fijo para medir al modelo y comparar versiones.

Cada línea de `pruebas/preguntas.jsonl` es una pregunta:

    {"id": "nmap-puertos", "question": "¿Cómo...?", "expect": ["nmap", "-p"]}

`expect` son palabras que una buena respuesta debería contener. La nota de
cada pregunta es la fracción de esas palabras que aparecen (sin distinguir
mayúsculas ni tildes). Es una medida sencilla y objetiva: no dice si la
respuesta es buena, pero sí detecta si cambia a peor entre versiones.
Cada pasada se guarda en `data/banco/` para poder compararlas.
"""

from __future__ import annotations

import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from ..errors import CoreError
from .config import LLMConfig
from .inference import complete
from .ollama import Ollama


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def load_questions(project_dir: Path) -> list[dict]:
    path = Path(project_dir) / "pruebas" / "preguntas.jsonl"
    if not path.is_file():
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
        questions.append({"id": str(q.get("id", n)), "question": q["question"],
                          "expect": [str(w) for w in q.get("expect", [])]})
    return questions


def score(answer: str, expect: list[str]) -> tuple[float | None, list[str]]:
    """Nota de 0 a 1 y palabras esperadas que faltan. Sin palabras: sin nota."""
    if not expect:
        return None, []
    plain = _plain(answer)
    missing = [w for w in expect if _plain(w) not in plain]
    return round(1 - len(missing) / len(expect), 3), missing


def run(client: Ollama, cfg: LLMConfig, project_dir: Path, data_dir: Path) -> dict:
    questions = load_questions(project_dir)
    if not questions:
        raise CoreError("invalid_bench", "pruebas/preguntas.jsonl has no questions")
    results = []
    for q in questions:
        out = complete(client, cfg, q["question"])
        s, missing = score(out["answer"], q["expect"])
        results.append({**q, "answer": out["answer"], "score": s, "missing": missing,
                        "tokens_per_second": out["stats"].get("tokens_per_second"),
                        "output_tokens": out["stats"].get("output_tokens"),
                        "total_ms": out["stats"].get("total_ms")})
    scored = [r["score"] for r in results if r["score"] is not None]
    speeds = [r["tokens_per_second"] for r in results if r["tokens_per_second"]]
    summary = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "questions": len(results),
        "mean_score": round(sum(scored) / len(scored), 3) if scored else None,
        "mean_tokens_per_second": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "results": results,
    }
    out_dir = Path(data_dir) / "banco"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = summary["at"].replace(":", "-")
    (out_dir / f"{stamp}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    return summary


def past_runs(data_dir: Path, limit: int = 20) -> list[dict]:
    """Pasadas anteriores, de la más reciente a la más antigua (sin las respuestas)."""
    folder = Path(data_dir) / "banco"
    if not folder.is_dir():
        return []
    runs = []
    for f in sorted(folder.glob("*.json"), reverse=True)[:limit]:
        d = json.loads(f.read_text(encoding="utf-8"))
        runs.append({k: d[k] for k in ("at", "config", "questions", "mean_score",
                                       "mean_tokens_per_second")} | {"results": d["results"]})
    return runs

"""Inferencia: usar el modelo ya entrenado para que responda.

`chat()` habla con Ollama y va emitiendo eventos que la interfaz pinta en
directo. Además de la respuesta, enseña lo que normalmente queda oculto:

- prompt: lo que de verdad recibe el modelo (prompt de sistema + conversación).
- thinking: el razonamiento previo, en modelos que lo admiten.
- stats: tokens generados, tokens por segundo, tiempo hasta el primer token,
  tiempo de carga y VRAM antes y después.

Un token es un trozo de palabra: «pentesting» pueden ser 2 o 3 tokens.
Cada conversación se guarda en `data/conversaciones.jsonl` del proyecto.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path

from ..errors import CoreError
from .config import LLMConfig
from .gpu import gpu_status
from .ollama import Ollama
from .rag import with_context

NS = 1e9  # Ollama da los tiempos en nanosegundos
ROLES = ("user", "assistant")


class ThinkSplitter:
    """Separa el razonamiento cuando el modelo lo escribe dentro del texto.

    Algunos modelos (p. ej. GGUF de Hugging Face entrenados para «pensar») no
    usan el canal de razonamiento de Ollama: escriben `<think>...</think>` en
    la propia respuesta. Aquí se separa en directo, aunque las etiquetas
    lleguen partidas entre trozos.
    """

    OPEN, CLOSE = "<think", "</think>"

    def __init__(self) -> None:
        self.mode = "start"   # start | think | answer
        self.buf = ""
        self.trim = False     # quitar el salto de línea que suele seguir a </think>

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        if self.mode == "start":
            stripped = self.buf.lstrip()
            if len(stripped) < len(self.OPEN) and self.OPEN.startswith(stripped):
                return out  # aún no se sabe si empieza con <think
            if stripped.startswith(self.OPEN):
                end = stripped.find(">")
                if end < 0:
                    return out
                self.mode, self.buf = "think", stripped[end + 1:]
            else:
                self.mode = "answer"
        if self.mode == "think":
            cut = self.buf.find(self.CLOSE)
            if cut >= 0:
                if cut:
                    out.append(("thinking", self.buf[:cut]))
                self.mode, self.buf, self.trim = "answer", self.buf[cut + len(self.CLOSE):], True
            else:
                keep = len(self.CLOSE) - 1  # por si la etiqueta de cierre llega partida
                if len(self.buf) > keep:
                    out.append(("thinking", self.buf[:-keep]))
                    self.buf = self.buf[-keep:]
                return out
        if self.mode == "answer" and self.trim:
            self.buf = self.buf.lstrip()
            self.trim = not self.buf
        if self.mode == "answer" and self.buf:
            out.append(("token", self.buf))
            self.buf = ""
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "thinking" if self.mode == "think" else "token"
        text, self.buf = self.buf, ""
        return [(kind, text)]


def build_messages(cfg: LLMConfig, history: list[dict], fragments: list[dict] | None = None) -> list[dict]:
    """Prompt completo: el de sistema delante y luego la conversación. Los fragmentos
    del RAG, si los hay, van dentro de la última pregunta (ver `rag.with_context`)."""
    msgs = []
    for m in history:
        if m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise CoreError("invalid_messages", "Each message needs role user/assistant and content")
        msgs.append({"role": m["role"], "content": m["content"]})
    if not msgs or msgs[-1]["role"] != "user" or not msgs[-1]["content"].strip():
        raise CoreError("invalid_messages", "The last message must be a non-empty user message")
    if fragments:
        msgs[-1] = {"role": "user", "content": with_context(msgs[-1]["content"], fragments)}
    system_text = cfg.system.strip()
    system = [{"role": "system", "content": system_text}] if system_text else []
    return system + msgs


def _rate(count: int | None, duration_ns: int | None) -> float | None:
    if not count or not duration_ns:
        return None
    return round(count / (duration_ns / NS), 2)


def stats_from(final: dict, started: float, first_token: float | None,
               gpu_before: dict | None, gpu_after: dict | None, loaded: list[dict]) -> dict:
    """Convierte el último trozo de Ollama en métricas legibles."""
    ms = lambda ns: round(ns / 1e6, 1) if ns else None  # noqa: E731
    return {
        "output_tokens": final.get("eval_count"),
        "tokens_per_second": _rate(final.get("eval_count"), final.get("eval_duration")),
        "prompt_tokens": final.get("prompt_eval_count"),
        "prompt_tokens_per_second": _rate(final.get("prompt_eval_count"),
                                          final.get("prompt_eval_duration")),
        "load_ms": ms(final.get("load_duration")),
        "total_ms": ms(final.get("total_duration")) or round((time.perf_counter() - started) * 1000, 1),
        "first_token_ms": round((first_token - started) * 1000, 1) if first_token else None,
        "done_reason": final.get("done_reason"),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "loaded_models": loaded,
    }


def chat(client: Ollama, cfg: LLMConfig, history: list[dict], log_dir: Path | None = None,
         gpu: Callable[[], dict | None] = gpu_status,
         should_stop: Callable[[], bool] = lambda: False,
         retrieve: Callable[[str], list[dict]] | None = None) -> Iterator[dict]:
    """Genera eventos: prompt, thinking*, token*, stats (o error).

    Si `should_stop()` se vuelve cierto (el usuario pulsa Parar o cierra la
    página), se corta la conexión con Ollama y este deja de generar."""
    build_messages(cfg, history)  # valida antes de buscar nada
    started = time.perf_counter()
    fragments: list[dict] = []
    if cfg.rag_enabled and retrieve is not None:
        t0 = time.perf_counter()
        fragments = retrieve(history[-1]["content"])
        yield {"type": "rag", "fragments": fragments,
               "ms": round((time.perf_counter() - t0) * 1000, 1)}
    messages = build_messages(cfg, history, fragments)
    gpu_before = gpu()
    yield {"type": "prompt", "model": cfg.model, "messages": messages, "options": cfg.options(),
           "think": cfg.think}

    answer, thinking, first_token, final = [], [], None, {}
    splitter = ThinkSplitter()
    stream = client.chat_stream(cfg.model, messages, cfg.options(), think=cfg.think)
    stopped = False
    for chunk in stream:
        if should_stop():
            stream.close()  # cierra la conexión: Ollama cancela la generación
            stopped = True
            break
        msg = chunk.get("message", {})
        if msg.get("thinking"):
            first_token = first_token or time.perf_counter()
            thinking.append(msg["thinking"])
            yield {"type": "thinking", "text": msg["thinking"]}
        if msg.get("content"):
            first_token = first_token or time.perf_counter()
            for kind, text in splitter.feed(msg["content"]):
                (thinking if kind == "thinking" else answer).append(text)
                yield {"type": kind, "text": text}
        if chunk.get("done"):
            final = chunk
    for kind, text in splitter.flush():
        (thinking if kind == "thinking" else answer).append(text)
        yield {"type": kind, "text": text}

    try:
        loaded = client.running()
    except CoreError:
        loaded = []
    stats = stats_from(final, started, first_token, gpu_before, gpu(), loaded)
    if stopped:
        stats["done_reason"] = "stopped"
    yield {"type": "stats", "stats": stats}

    if log_dir is not None:
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "config": cfg.to_dict(), "messages": messages, "thinking": "".join(thinking),
                  "rag": [{k: f[k] for k in ("doc", "n", "score")} for f in fragments],
                  "answer": "".join(answer), "stats": stats}
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "conversaciones.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def complete(client: Ollama, cfg: LLMConfig, question: str,
             should_stop: Callable[[], bool] = lambda: False,
             retrieve: Callable[[str], list[dict]] | None = None) -> dict:
    """Respuesta completa, sin streaming (para el banco de preguntas)."""
    out = {"answer": "", "thinking": "", "stats": {}, "rag": []}
    for ev in chat(client, cfg, [{"role": "user", "content": question}], gpu=lambda: None,
                   should_stop=should_stop, retrieve=retrieve):
        if ev["type"] == "rag":
            out["rag"] = [{k: f[k] for k in ("doc", "n", "score")} for f in ev["fragments"]]
        if ev["type"] == "token":
            out["answer"] += ev["text"]
        elif ev["type"] == "thinking":
            out["thinking"] += ev["text"]
        elif ev["type"] == "stats":
            out["stats"] = ev["stats"]
    return out


def history(log_dir: Path, limit: int = 20) -> list[dict]:
    path = Path(log_dir) / "conversaciones.jsonl"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines) if line.strip()]

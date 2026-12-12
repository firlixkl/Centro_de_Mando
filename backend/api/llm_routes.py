"""Rutas de proyectos y de modelos de lenguaje. Capa fina sobre `core.projects`
y `core.llm`; no toca nada del machine learning clásico."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core import CoreError
from core.llm import LLMConfig, Ollama, bench, inference, load_config, save_config
from core.llm.gpu import gpu_status
from core.projects import Projects

HEARTBEAT_S = 2.0  # mientras el modelo no escribe, se envía un «ping» para que nadie corte la conexión


class ProjectBody(BaseModel):
    name: str
    goal: str = ""
    kind: str = "classic"


class ChatBody(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    model: str | None = None  # para comparar: usa otro modelo con el resto de la configuración


def llm_router(projects: Projects, client: Ollama | None = None) -> APIRouter:
    client = client or Ollama()
    runner = bench.BenchRunner()
    r = APIRouter(prefix="/api")

    # -------------------------------------------------------------- proyectos
    @r.get("/projects")
    def list_projects():
        return projects.list()

    @r.post("/projects")
    def create_project(body: ProjectBody):
        return projects.create(body.name, body.goal, body.kind)

    @r.get("/projects/{slug}")
    def get_project(slug: str):
        return projects.get(slug)

    # ------------------------------------------------------- servidor y GPU
    @r.get("/llm/status")
    def status():
        """¿Responde Ollama? ¿Qué hay cargado? ¿Cuánta VRAM queda?"""
        out: dict[str, Any] = {"url": client.base_url, "gpu": gpu_status()}
        try:
            out.update(ok=True, version=client.version(), loaded=client.running())
        except CoreError as exc:
            out.update(ok=False, error=exc.message, loaded=[])
        return out

    @r.get("/llm/models")
    def list_models():
        return client.models()

    # --------------------------------------------------- modelo del proyecto
    @r.get("/projects/{slug}/llm/config")
    def get_config(slug: str):
        return load_config(projects.path(slug)).to_dict()

    @r.put("/projects/{slug}/llm/config")
    def put_config(slug: str, body: dict[str, Any]):
        return save_config(projects.path(slug), body).to_dict()

    @r.post("/projects/{slug}/llm/chat")
    def chat(slug: str, body: ChatBody):
        """Respuesta en directo como Server-Sent Events: una línea `data: {...}`
        por evento (prompt, thinking, token, stats o error)."""
        folder = projects.path(slug)
        cfg = load_config(folder)
        if body.model:
            cfg = LLMConfig.from_dict({**cfg.to_dict(), "model": body.model})
        inference.build_messages(cfg, body.messages)  # valida antes de empezar a emitir

        def events():
            # El modelo se lee en un hilo aparte. Si tarda en empezar (por ejemplo
            # porque Ollama está ocupado con otra petición), aquí se mandan
            # comentarios SSE («: ping») para que el navegador no dé la conexión
            # por muerta, y un evento «waiting» para que la interfaz lo explique.
            q: queue.Queue = queue.Queue()
            stop = threading.Event()

            def produce():
                try:
                    for ev in inference.chat(client, cfg, body.messages,
                                             log_dir=projects.data_dir(slug), should_stop=stop.is_set):
                        q.put(ev)
                except CoreError as exc:
                    q.put({"type": "error", "code": exc.code, "message": exc.message})
                except Exception as exc:  # noqa: BLE001 - que llegue a la interfaz
                    q.put({"type": "error", "code": "unexpected", "message": repr(exc)})
                finally:
                    q.put(None)

            threading.Thread(target=produce, name=f"chat-{slug}", daemon=True).start()
            waited, writing = 0.0, False
            try:
                while True:
                    try:
                        ev = q.get(timeout=HEARTBEAT_S)
                    except queue.Empty:
                        waited += HEARTBEAT_S
                        if not writing:
                            yield f"data: {json.dumps({'type': 'waiting', 'seconds': waited})}\n\n"
                        else:
                            yield ": ping\n\n"
                        continue
                    if ev is None:
                        break
                    writing = writing or ev["type"] in ("token", "thinking")
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            finally:
                stop.set()  # el cliente se fue o se acabó: que Ollama deje de generar

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @r.get("/projects/{slug}/llm/history")
    def chat_history(slug: str, limit: int = 20):
        return inference.history(projects.data_dir(slug), limit)

    # ------------------------------------------------------ banco de preguntas
    @r.get("/projects/{slug}/llm/bench")
    def get_bench(slug: str):
        return {"questions": bench.load_questions(projects.path(slug)),
                "runs": bench.past_runs(projects.data_dir(slug))}

    @r.post("/projects/{slug}/llm/bench")
    def run_bench(slug: str):
        """Lanza el banco en segundo plano; el progreso se consulta con GET .../bench/status."""
        folder = projects.path(slug)
        cfg = load_config(folder)
        if not bench.load_questions(folder):
            raise CoreError("invalid_bench", "pruebas/preguntas.jsonl has no questions")
        return runner.start(slug, lambda **kw: bench.run(client, cfg, folder, projects.data_dir(slug), **kw))

    @r.get("/projects/{slug}/llm/bench/status")
    def bench_status(slug: str):
        projects.path(slug)
        return runner.status(slug)

    @r.post("/projects/{slug}/llm/bench/cancel")
    def bench_cancel(slug: str):
        projects.path(slug)
        return runner.cancel(slug)

    return r

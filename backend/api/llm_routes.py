"""Rutas de proyectos y de modelos de lenguaje. Capa fina sobre `core.projects`
y `core.llm`; no toca nada del machine learning clásico."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core import CoreError
from core.llm import Ollama, bench, inference, load_config, save_config
from core.llm.gpu import gpu_status
from core.projects import Projects


class ProjectBody(BaseModel):
    name: str
    goal: str = ""
    kind: str = "classic"


class ChatBody(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)


def llm_router(projects: Projects, client: Ollama | None = None) -> APIRouter:
    client = client or Ollama()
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
        inference.build_messages(cfg, body.messages)  # valida antes de empezar a emitir

        def events():
            try:
                for ev in inference.chat(client, cfg, body.messages,
                                         log_dir=projects.data_dir(slug)):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except CoreError as exc:
                err = {"type": "error", "code": exc.code, "message": exc.message}
                yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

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
        folder = projects.path(slug)
        return bench.run(client, load_config(folder), folder, projects.data_dir(slug))

    return r

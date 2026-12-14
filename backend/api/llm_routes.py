"""Rutas de proyectos y de modelos de lenguaje. Capa fina sobre `core.projects`
y `core.llm`; no toca nada del machine learning clásico."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core import CoreError
from core.llm import LLMConfig, Ollama, bench, inference, load_config, prompts, rag, save_config, service, update_config
from core.llm.gpu import gpu_status
from core.projects import Projects

HEARTBEAT_S = 2.0  # mientras el modelo no escribe, se envía un «ping» para que nadie corte la conexión


class ProjectBody(BaseModel):
    name: str
    goal: str = ""
    kind: str = "classic"


class SearchBody(BaseModel):
    query: str
    k: int | None = Field(None, ge=1, le=12)


class PromptBody(BaseModel):
    name: str
    text: str
    description: str = ""


class ChatBody(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    model: str | None = None  # para comparar: usa otro modelo con el resto de la configuración


def llm_router(projects: Projects, client: Ollama | None = None) -> APIRouter:
    client = client or Ollama()
    runner = bench.BenchRunner()
    indexer = bench.BenchRunner()   # mismo mecanismo: trabajo en segundo plano con progreso

    def retriever(slug: str, cfg: LLMConfig):
        """Función que busca fragmentos para una pregunta (o None si el RAG está apagado)."""
        if not cfg.rag_enabled:
            return None
        data = projects.data_dir(slug)
        return lambda q: rag.search(client, cfg.embed_model, data, q, cfg.rag_top_k, cfg.rag_min_score,
                                    cfg.rag_hybrid)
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

    @r.post("/llm/start")
    def start_ollama():
        """Enciende Ollama (el botón «Ollama apagado» de la interfaz)."""
        def up() -> bool:
            try:
                client.version()
                return True
            except CoreError:
                return False
        return service.start_ollama(up, projects.general_data)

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

    @r.patch("/projects/{slug}/llm/config")
    def patch_config(slug: str, body: dict[str, Any]):
        """Cambia solo los campos enviados (lo que usa la interfaz)."""
        return update_config(projects.path(slug), body).to_dict()

    # ------------------------------------------- biblioteca de prompts de sistema
    @r.get("/projects/{slug}/llm/prompts")
    def list_prompts(slug: str):
        return prompts.list_prompts(projects.path(slug))

    @r.post("/projects/{slug}/llm/prompts")
    def save_prompt(slug: str, body: PromptBody):
        return prompts.save_prompt(projects.path(slug), body.name, body.text, body.description)

    @r.delete("/projects/{slug}/llm/prompts/{pid}")
    def delete_prompt(slug: str, pid: str):
        prompts.delete_prompt(projects.path(slug), pid)
        return {"ok": True}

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
                                             log_dir=projects.data_dir(slug), should_stop=stop.is_set,
                                             retrieve=retriever(slug, cfg)):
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
    def get_bench(slug: str, set: str = bench.DEFAULT_SET):  # noqa: A002 - nombre del parámetro en la URL
        folder = projects.path(slug)
        return {"set": set, "sets": bench.list_sets(folder), "questions": bench.load_questions(folder, set),
                "runs": bench.past_runs(projects.data_dir(slug))}

    @r.post("/projects/{slug}/llm/bench")
    def run_bench(slug: str, set: str = bench.DEFAULT_SET):  # noqa: A002
        """Lanza el banco en segundo plano; el progreso se consulta con GET .../bench/status."""
        folder = projects.path(slug)
        cfg = load_config(folder)
        if not bench.load_questions(folder, set):
            raise CoreError("invalid_bench", f"pruebas/{set}.jsonl has no questions")
        return runner.start(slug, lambda **kw: bench.run(client, cfg, folder, projects.data_dir(slug),
                                                          retrieve=retriever(slug, cfg), set_name=set, **kw))

    @r.get("/projects/{slug}/llm/bench/status")
    def bench_status(slug: str):
        projects.path(slug)
        return runner.status(slug)

    @r.post("/projects/{slug}/llm/bench/cancel")
    def bench_cancel(slug: str):
        projects.path(slug)
        return runner.cancel(slug)

    # --------------------------------------------------------------------- RAG
    @r.get("/projects/{slug}/rag")
    def rag_status(slug: str):
        return rag.status(projects.path(slug), projects.data_dir(slug))

    @r.post("/projects/{slug}/rag/docs")
    def rag_upload(slug: str, file: UploadFile = File(...)):
        folder = projects.path(slug)
        content = file.file.read(rag.MAX_DOC_BYTES + 1)
        return {"name": rag.save_doc(folder, file.filename or "", content)}

    @r.delete("/projects/{slug}/rag/docs/{name}")
    def rag_delete(slug: str, name: str):
        rag.delete_doc(projects.path(slug), name)
        return {"ok": True}

    @r.post("/projects/{slug}/rag/index")
    def rag_index(slug: str):
        """Indexa en segundo plano; el progreso se consulta en GET .../rag/index/status."""
        folder = projects.path(slug)
        cfg = load_config(folder)
        return indexer.start(slug, lambda **kw: rag.build_index(
            client, cfg.embed_model, folder, projects.data_dir(slug), **kw))

    @r.get("/projects/{slug}/rag/index/status")
    def rag_index_status(slug: str):
        projects.path(slug)
        return indexer.status(slug)

    @r.post("/projects/{slug}/rag/search")
    def rag_search(slug: str, body: SearchBody):
        """Probar la búsqueda sin preguntar al modelo: qué fragmentos encontraría."""
        cfg = load_config(projects.path(slug))
        if not body.query.strip():
            raise CoreError("invalid_messages", "Empty query")
        return rag.search(client, cfg.embed_model, projects.data_dir(slug), body.query,
                          body.k or cfg.rag_top_k, 0.0, cfg.rag_hybrid)

    return r

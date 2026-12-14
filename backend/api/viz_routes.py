"""Rutas de «Ver por dentro». Si torch/transformers no están instalados,
`/api/viz/status` lo dice y el resto responde con un error claro."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from core import CoreError
from core.llm import bench, load_config, rag
from core.projects import Projects
from core.viz import available
from core.viz.projection import pca3

DEFAULT_VIZ_MODEL = "Qwen/Qwen3-1.7B"


class LoadBody(BaseModel):
    model: str = DEFAULT_VIZ_MODEL


class AnalyzeBody(BaseModel):
    prompt: str
    max_new_tokens: int = 40
    use_system: bool = True
    use_rag: bool = False   # añadir los fragmentos del RAG, como en el chat


class ProjectionBody(BaseModel):
    extra: list[str] = Field(default_factory=list)
    use_system: bool = False


def viz_router(projects: Projects, engine=None, ollama=None) -> APIRouter:
    r = APIRouter(prefix="/api")
    holder: dict = {"engine": engine}

    def get_engine():
        ok, why = available()
        if not ok and holder["engine"] is None:
            raise CoreError("viz_not_installed",
                            f"PyTorch/transformers are not installed ({why}). Run: python3 run.py setup-viz",
                            status=503)
        if holder["engine"] is None:
            from core.viz.engine import VizEngine
            holder["engine"] = VizEngine()
        return holder["engine"]

    def system_of(slug: str, use: bool) -> str | None:
        if not use:
            return None
        try:
            return load_config(projects.path(slug)).system or None
        except CoreError:
            return None

    @r.get("/viz/status")
    def status():
        ok, why = available()
        base = {"installed": ok or holder["engine"] is not None, "reason": why,
                "default_model": DEFAULT_VIZ_MODEL}
        if holder["engine"] is not None:
            base.update(holder["engine"].status())
        else:
            base.update(state="idle", model=None)
        return base

    @r.post("/viz/load")
    def load(body: LoadBody):
        # Ollama y PyTorch comparten la GPU: se le piden sus modelos de vuelta
        # (se recargan solos la próxima vez que se chatee).
        free = (lambda: ollama.unload_all()) if ollama is not None else (lambda: None)
        return get_engine().load(body.model.strip() or DEFAULT_VIZ_MODEL, free_vram=free)

    @r.post("/viz/unload")
    def unload():
        return get_engine().unload()

    def rag_context(slug: str, prompt: str) -> tuple[str, list[dict]]:
        """Devuelve la pregunta con las notas delante (como en el chat) y los fragmentos."""
        """Los mismos fragmentos que recibiría el modelo en el chat (si el RAG está activo)."""
        try:
            cfg = load_config(projects.path(slug))
        except CoreError:
            return "", []
        if not cfg.rag_enabled or ollama is None:
            return prompt, []
        frags = rag.search(ollama, cfg.embed_model, projects.data_dir(slug), prompt,
                           cfg.rag_top_k, cfg.rag_min_score, cfg.rag_hybrid)
        return rag.with_context(prompt, frags), frags

    @r.post("/projects/{slug}/viz/analyze")
    def analyze(slug: str, body: AnalyzeBody):
        projects.path(slug)
        prompt, fragments = body.prompt, []
        if body.use_rag:
            prompt, fragments = rag_context(slug, body.prompt)
        out = get_engine().analyze(prompt, system_of(slug, body.use_system), body.max_new_tokens)
        return {**out, "prompt": body.prompt, "rag": fragments}

    @r.get("/viz/attention")
    def attention(layer: int, head: int | None = None):
        return get_engine().attention(layer, head)

    @r.post("/projects/{slug}/viz/projection")
    def projection(slug: str, body: ProjectionBody):
        """Las preguntas del banco (y las que añadas) en 3D, coloreadas por categoría."""
        folder = projects.path(slug)
        # Todas las preguntas de todos los bancos (las de otros bancos llevan su nombre delante).
        items, seen = [], set()
        for name in bench.list_sets(folder):
            for q in bench.load_questions(folder, name):
                if q["question"] in seen:
                    continue
                seen.add(q["question"])
                cat = q["category"] if name == bench.DEFAULT_SET else f"{name} · {q['category']}"
                items.append({"label": q["question"], "category": cat, "id": f"{name}-{q['id']}"})
        items += [{"label": t, "category": "tus preguntas", "id": f"extra-{i}"}
                  for i, t in enumerate(x for x in body.extra if x.strip())]
        if len(items) < 3:
            raise CoreError("invalid_param", "Need at least three questions to project")
        vecs, layer = get_engine().embed([it["label"] for it in items], system_of(slug, body.use_system))
        coords, explained = pca3(vecs)
        return {"layer": layer, "explained": explained,
                "points": [{**it, "x": c[0], "y": c[1], "z": c[2]} for it, c in zip(items, coords)]}

    return r

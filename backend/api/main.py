"""API HTTP: una capa fina sobre `core`. Aquí no hay lógica de ML.

Documentación interactiva en http://localhost:8000/docs
Se arranca con: uvicorn --factory api.main:create_app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
import shutil
import tempfile
from pathlib import Path
import threading
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core import CoreError, Workspace, cleaning, datasets, groups, models, presets, training
from core.jobs import JobManager
from core.llm import Ollama
from core.projects import GENERAL, Projects

from .llm_routes import llm_router
from .viz_routes import viz_router

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROJECT_HEADER = "X-Project"


class ProjectHub:
    """Un `Workspace` (base de datos + modelos) y una cola de trabajos por proyecto.

    Así cada proyecto queda aislado: los datasets y modelos de «goles» no se
    mezclan con los de «pentesting». Se crean la primera vez que se usan.
    """

    def __init__(self, projects: Projects, general: Workspace):
        self.projects = projects
        self._ws: dict[str, Workspace] = {GENERAL: general}
        self._jobs: dict[str, JobManager] = {GENERAL: JobManager(general)}
        self._lock = threading.Lock()

    def workspace(self, slug: str) -> Workspace:
        with self._lock:
            if slug not in self._ws:
                self._ws[slug] = Workspace(self.projects.data_dir(slug))
                self._jobs[slug] = JobManager(self._ws[slug])
            return self._ws[slug]

    def jobs(self, slug: str) -> JobManager:
        self.workspace(slug)
        return self._jobs[slug]

    def shutdown(self) -> None:
        for jm in self._jobs.values():
            jm.shutdown()


def current_project(request: Request) -> str:
    """Proyecto activo: cabecera X-Project o parámetro ?project=; si no, «general»."""
    return request.headers.get(PROJECT_HEADER) or request.query_params.get("project") or GENERAL


def project_ws(request: Request) -> Workspace:
    return request.app.state.hub.workspace(current_project(request))


def project_jobs(request: Request) -> JobManager:
    return request.app.state.hub.jobs(current_project(request))


WS = Annotated[Workspace, Depends(project_ws)]
Jobs = Annotated[JobManager, Depends(project_jobs)]


class RowValues(BaseModel):
    values: dict[str, Any]


class TrainBody(BaseModel):
    dataset_id: int
    target: str
    features: dict[str, str]
    task: str
    algorithm: str
    params: dict[str, Any] = Field(default_factory=dict)
    test_size: float = 0.2
    name: str | None = None
    advanced: dict[str, Any] = Field(default_factory=dict)
    metric: str | None = None
    cv_folds: int = 0
    fixed_test: bool = True
    group_id: int | None = None


class ThresholdBody(BaseModel):
    positive: str | None = None
    threshold: float | None = None


class EvaluateBody(BaseModel):
    dataset_id: int


class GroupBody(BaseModel):
    name: str
    goal: str = ""
    metric: str | None = None


class GroupModels(BaseModel):
    model_ids: list[int]


class CleanBody(BaseModel):
    ops: dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = True
    mode: str = "new"          # new | replace
    name: str | None = None


class LabelNames(BaseModel):
    names: dict[str, str]


class PresetBody(BaseModel):
    name: str
    config: dict[str, Any]


class PredictBody(BaseModel):
    rows: list[dict[str, Any]]


def create_app(data_dir: str | Path | None = None, projects_dir: str | Path | None = None,
               ollama=None, viz_engine=None) -> FastAPI:
    """`data_dir` es el proyecto «general»; `projects_dir`, la carpeta `proyectos/`
    (por defecto, junto a `data_dir`). `ollama` permite inyectar un cliente falso."""
    data_dir = Path(data_dir or os.environ.get("CDM_DATA_DIR", DEFAULT_DATA_DIR))
    projects_dir = Path(projects_dir or os.environ.get("CDM_PROJECTS_DIR", data_dir.parent / "proyectos"))
    hub = ProjectHub(Projects(projects_dir, data_dir), Workspace(data_dir))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        hub.shutdown()  # al parar el servidor, cancela entrenamientos en curso

    app = FastAPI(title="Centro de mando ML", version="0.3.0", lifespan=lifespan)
    app.state.hub = hub
    app.state.ws = hub.workspace(GENERAL)
    app.add_middleware(
        CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"], allow_headers=["*"],
    )

    @app.exception_handler(CoreError)
    async def core_error(_: Request, exc: CoreError):
        return JSONResponse(status_code=exc.status, content={
            "code": exc.code, "message": exc.message, "params": exc.params,
        })

    api = APIRouter(prefix="/api")

    # ---------------------------------------------------------------- general
    @api.get("/health")
    def health():
        # `app` permite al lanzador y a la interfaz comprobar que hablan con
        # Centro de mando y no con otro programa que ocupe el mismo puerto.
        return {"ok": True, "app": "centro-de-mando", "version": app.version}

    @api.get("/algorithms")
    def list_algorithms():
        return [s.to_dict() for s in models.available()]

    # --------------------------------------------------------------- datasets
    @api.get("/datasets")
    def list_datasets(ws: WS):
        return datasets.list_datasets(ws)

    @api.post("/datasets")
    def upload_dataset(ws: WS, file: UploadFile = File(...), name: str = Form("")):
        # Se guarda a disco en bloques y se importa por bloques: no se carga
        # el fichero entero en memoria.
        suffix = Path(file.filename or "data.csv").suffix or ".csv"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
            tmp_path = Path(tmp.name)
        try:
            return datasets.import_csv(ws, tmp_path, name.strip() or Path(file.filename or "dataset").stem)
        finally:
            tmp_path.unlink(missing_ok=True)

    @api.get("/datasets/{ds_id}")
    def get_dataset(ds_id: int, ws: WS):
        return datasets.get_dataset(ws, ds_id)

    @api.delete("/datasets/{ds_id}")
    def delete_dataset(ds_id: int, ws: WS):
        datasets.delete_dataset(ws, ds_id)
        return {"ok": True}

    @api.get("/datasets/{ds_id}/rows")
    def get_rows(ds_id: int, ws: WS, offset: int = 0, limit: int = 50):
        return datasets.get_rows(ws, ds_id, offset, limit)

    @api.get("/datasets/{ds_id}/profile")
    def profile(ds_id: int, ws: WS):
        return datasets.profile(ws, ds_id)

    @api.get("/datasets/{ds_id}/quality")
    def quality(ds_id: int, ws: WS, target: str | None = None):
        return cleaning.quality(ws, ds_id, target or None)

    @api.post("/datasets/{ds_id}/clean")
    def clean(ds_id: int, body: CleanBody, ws: WS):
        return cleaning.clean(ws, ds_id, body.ops, body.dry_run, body.mode, body.name)

    @api.post("/datasets/{ds_id}/rows")
    def add_row(ds_id: int, body: RowValues, ws: WS):
        return {"rowid": datasets.add_row(ws, ds_id, body.values)}

    @api.put("/datasets/{ds_id}/rows/{rowid}")
    def update_row(ds_id: int, rowid: int, body: RowValues, ws: WS):
        datasets.update_row(ws, ds_id, rowid, body.values)
        return {"ok": True}

    @api.delete("/datasets/{ds_id}/rows/{rowid}")
    def delete_row(ds_id: int, rowid: int, ws: WS):
        datasets.delete_row(ws, ds_id, rowid)
        return {"ok": True}

    # ----------------------------------------------------------------- models
    @api.get("/training/options")
    def training_options():
        """Opciones avanzadas comunes (datos, curva, preprocesado)."""
        return training.general_options()

    @api.post("/models/train")
    def train(body: TrainBody, ws: WS):
        """Entrena y espera al resultado (cómodo desde scripts)."""
        return training.train(ws, training.TrainRequest(**body.model_dump()))

    # ------------------------------------------------- trabajos en segundo plano
    @api.post("/jobs")
    def start_job(body: TrainBody, jobs: Jobs):
        return jobs.start(training.TrainRequest(**body.model_dump()))

    @api.get("/jobs")
    def list_jobs(jobs: Jobs):
        return jobs.list()

    @api.get("/jobs/{job_id}")
    def get_job(job_id: str, jobs: Jobs):
        return jobs.get(job_id)

    @api.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, jobs: Jobs):
        return jobs.cancel(job_id)

    # ---------------------------------------------------------------- presets
    @api.get("/presets")
    def list_presets(ws: WS):
        return presets.list_presets(ws)

    @api.post("/presets")
    def save_preset(body: PresetBody, ws: WS):
        return presets.save_preset(ws, body.name, body.config)

    @api.delete("/presets/{preset_id}")
    def delete_preset(preset_id: int, ws: WS):
        presets.delete_preset(ws, preset_id)
        return {"ok": True}

    @api.get("/models")
    def list_models(ws: WS):
        return training.list_models(ws)

    @api.get("/models/{model_id}")
    def get_model(model_id: int, ws: WS):
        return training.get_model(ws, model_id)

    @api.put("/models/{model_id}/labels")
    def set_labels(model_id: int, body: LabelNames, ws: WS):
        return training.set_label_names(ws, model_id, body.names)

    @api.get("/models/{model_id}/threshold")
    def get_threshold(model_id: int, ws: WS, positive: str | None = None):
        return training.threshold_info(ws, model_id, positive)

    @api.put("/models/{model_id}/threshold")
    def put_threshold(model_id: int, body: ThresholdBody, ws: WS):
        return training.set_threshold(ws, model_id, body.positive, body.threshold)

    @api.get("/models/{model_id}/evaluations")
    def list_evaluations(model_id: int, ws: WS):
        return training.list_evaluations(ws, model_id)

    @api.post("/models/{model_id}/evaluations")
    def evaluate(model_id: int, body: EvaluateBody, ws: WS):
        return training.evaluate_on_dataset(ws, model_id, body.dataset_id)

    @api.post("/models/{model_id}/retrain")
    def retrain(model_id: int, ws: WS, jobs: Jobs):
        """Relanza el mismo entrenamiento (mismos datos y parámetros) en segundo plano."""
        return jobs.start(training.retrain_request(ws, model_id))

    # ----------------------------------------------------------------- grupos
    @api.get("/groups")
    def list_groups(ws: WS):
        return groups.list_groups(ws)

    @api.post("/groups")
    def create_group(body: GroupBody, ws: WS):
        return groups.create_group(ws, body.name, body.goal, body.metric)

    @api.put("/groups/{group_id}")
    def update_group(group_id: int, body: GroupBody, ws: WS):
        return groups.update_group(ws, group_id, body.name, body.goal, body.metric)

    @api.delete("/groups/{group_id}")
    def delete_group(group_id: int, ws: WS):
        groups.delete_group(ws, group_id)
        return {"ok": True}

    @api.post("/groups/{group_id}/models")
    def add_group_models(group_id: int, body: GroupModels, ws: WS):
        return groups.add_models(ws, group_id, body.model_ids)

    @api.delete("/groups/{group_id}/models/{model_id}")
    def remove_group_model(group_id: int, model_id: int, ws: WS):
        return groups.remove_model(ws, group_id, model_id)

    @api.delete("/models/{model_id}")
    def delete_model(model_id: int, ws: WS):
        training.delete_model(ws, model_id)
        return {"ok": True}

    @api.post("/models/{model_id}/predict")
    def predict(model_id: int, body: PredictBody, ws: WS):
        return {"results": training.predict(ws, model_id, body.rows)}

    app.include_router(api)
    ollama = ollama or Ollama()
    app.include_router(llm_router(hub.projects, ollama))
    app.include_router(viz_router(hub.projects, viz_engine, ollama))
    return app


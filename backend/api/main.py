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
from typing import Any

from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core import CoreError, Workspace, cleaning, datasets, models, presets, training
from core.jobs import JobManager

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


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


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    ws = Workspace(data_dir or os.environ.get("CDM_DATA_DIR", DEFAULT_DATA_DIR))
    jobs = JobManager(ws)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        jobs.shutdown()  # al parar el servidor, cancela entrenamientos en curso

    app = FastAPI(title="Centro de mando ML", version="0.2.0", lifespan=lifespan)
    app.state.ws = ws
    app.state.jobs = jobs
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
        return {"ok": True}

    @api.get("/algorithms")
    def list_algorithms():
        return [s.to_dict() for s in models.available()]

    # --------------------------------------------------------------- datasets
    @api.get("/datasets")
    def list_datasets():
        return datasets.list_datasets(ws)

    @api.post("/datasets")
    def upload_dataset(file: UploadFile = File(...), name: str = Form("")):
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
    def get_dataset(ds_id: int):
        return datasets.get_dataset(ws, ds_id)

    @api.delete("/datasets/{ds_id}")
    def delete_dataset(ds_id: int):
        datasets.delete_dataset(ws, ds_id)
        return {"ok": True}

    @api.get("/datasets/{ds_id}/rows")
    def get_rows(ds_id: int, offset: int = 0, limit: int = 50):
        return datasets.get_rows(ws, ds_id, offset, limit)

    @api.get("/datasets/{ds_id}/profile")
    def profile(ds_id: int):
        return datasets.profile(ws, ds_id)

    @api.get("/datasets/{ds_id}/quality")
    def quality(ds_id: int, target: str | None = None):
        return cleaning.quality(ws, ds_id, target or None)

    @api.post("/datasets/{ds_id}/clean")
    def clean(ds_id: int, body: CleanBody):
        return cleaning.clean(ws, ds_id, body.ops, body.dry_run, body.mode, body.name)

    @api.post("/datasets/{ds_id}/rows")
    def add_row(ds_id: int, body: RowValues):
        return {"rowid": datasets.add_row(ws, ds_id, body.values)}

    @api.put("/datasets/{ds_id}/rows/{rowid}")
    def update_row(ds_id: int, rowid: int, body: RowValues):
        datasets.update_row(ws, ds_id, rowid, body.values)
        return {"ok": True}

    @api.delete("/datasets/{ds_id}/rows/{rowid}")
    def delete_row(ds_id: int, rowid: int):
        datasets.delete_row(ws, ds_id, rowid)
        return {"ok": True}

    # ----------------------------------------------------------------- models
    @api.get("/training/options")
    def training_options():
        """Opciones avanzadas comunes (datos, curva, preprocesado)."""
        return training.general_options()

    @api.post("/models/train")
    def train(body: TrainBody):
        """Entrena y espera al resultado (cómodo desde scripts)."""
        return training.train(ws, training.TrainRequest(**body.model_dump()))

    # ------------------------------------------------- trabajos en segundo plano
    @api.post("/jobs")
    def start_job(body: TrainBody):
        return jobs.start(training.TrainRequest(**body.model_dump()))

    @api.get("/jobs")
    def list_jobs():
        return jobs.list()

    @api.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return jobs.get(job_id)

    @api.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return jobs.cancel(job_id)

    # ---------------------------------------------------------------- presets
    @api.get("/presets")
    def list_presets():
        return presets.list_presets(ws)

    @api.post("/presets")
    def save_preset(body: PresetBody):
        return presets.save_preset(ws, body.name, body.config)

    @api.delete("/presets/{preset_id}")
    def delete_preset(preset_id: int):
        presets.delete_preset(ws, preset_id)
        return {"ok": True}

    @api.get("/models")
    def list_models():
        return training.list_models(ws)

    @api.get("/models/{model_id}")
    def get_model(model_id: int):
        return training.get_model(ws, model_id)

    @api.put("/models/{model_id}/labels")
    def set_labels(model_id: int, body: LabelNames):
        return training.set_label_names(ws, model_id, body.names)

    @api.delete("/models/{model_id}")
    def delete_model(model_id: int):
        training.delete_model(ws, model_id)
        return {"ok": True}

    @api.post("/models/{model_id}/predict")
    def predict(model_id: int, body: PredictBody):
        return {"results": training.predict(ws, model_id, body.rows)}

    app.include_router(api)
    return app


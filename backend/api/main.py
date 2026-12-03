"""API HTTP: una capa fina sobre `core`. Aquí no hay lógica de ML.

Documentación interactiva en http://localhost:8000/docs
Se arranca con: uvicorn --factory api.main:create_app
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core import CoreError, Workspace, datasets, models, training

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


class PredictBody(BaseModel):
    rows: list[dict[str, Any]]


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    ws = Workspace(data_dir or os.environ.get("CDM_DATA_DIR", DEFAULT_DATA_DIR))
    app = FastAPI(title="Centro de mando ML", version="0.1.0")
    app.state.ws = ws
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
    @api.post("/models/train")
    def train(body: TrainBody):
        return training.train(ws, training.TrainRequest(**body.model_dump()))

    @api.get("/models")
    def list_models():
        return training.list_models(ws)

    @api.get("/models/{model_id}")
    def get_model(model_id: int):
        return training.get_model(ws, model_id)

    @api.delete("/models/{model_id}")
    def delete_model(model_id: int):
        training.delete_model(ws, model_id)
        return {"ok": True}

    @api.post("/models/{model_id}/predict")
    def predict(model_id: int, body: PredictBody):
        return {"results": training.predict(ws, model_id, body.rows)}

    app.include_router(api)
    return app


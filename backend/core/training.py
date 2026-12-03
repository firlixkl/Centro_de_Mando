"""Entrenar, evaluar, guardar, listar, borrar y probar modelos."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import datasets, models
from .errors import CoreError
from .preprocessing import build_preprocessor, prepare_frame, validate_features
from .workspace import Workspace

MIN_ROWS = 5


@dataclass
class TrainRequest:
    dataset_id: int
    target: str
    features: dict[str, str]          # columna -> numeric | categorical | text
    task: str                          # classification | regression
    algorithm: str
    params: dict[str, Any] = field(default_factory=dict)
    test_size: float = 0.2
    name: str | None = None
    random_state: int = 42


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _classification_metrics(y_true, y_pred) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "f1_macro": float(skm.f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(skm.precision_score(y_true, y_pred, average="macro",
                                                     zero_division=0)),
        "recall_macro": float(skm.recall_score(y_true, y_pred, average="macro",
                                               zero_division=0)),
        "confusion_matrix": {
            "labels": labels,
            "matrix": skm.confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def _regression_metrics(y_true, y_pred) -> dict:
    return {
        "r2": float(skm.r2_score(y_true, y_pred)),
        "mae": float(skm.mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(skm.mean_squared_error(y_true, y_pred))),
    }


def train(ws: Workspace, req: TrainRequest) -> dict:
    spec = models.get(req.algorithm)
    if req.task not in spec.tasks:
        raise CoreError("task_not_supported",
                        f"{req.algorithm} does not support {req.task}", task=req.task)
    if req.target in req.features:
        raise CoreError("target_in_features", "The target cannot also be an input")
    validate_features(req.features)
    if not 0.05 <= req.test_size <= 0.5:
        raise CoreError("invalid_test_size", "test_size must be between 0.05 and 0.5")
    params = spec.resolve_params(req.params)
    ds = datasets.get_dataset(ws, req.dataset_id)

    df = datasets.load_frame(ws, req.dataset_id, [req.target, *req.features])
    y = df[req.target]
    if req.task == "regression":
        y = pd.to_numeric(y, errors="coerce")
    keep = y.notna()
    df, y = df[keep], y[keep]
    if req.task == "classification":
        y = y.astype(str)
    if len(df) < MIN_ROWS:
        raise CoreError("too_few_rows", f"Need at least {MIN_ROWS} rows with a target value",
                        min_rows=MIN_ROWS)
    if req.task == "classification" and y.nunique() < 2:
        raise CoreError("single_class", "The target needs at least two different classes")

    X = prepare_frame(df, req.features)
    stratify = None
    if req.task == "classification" and y.value_counts().min() >= 2:
        stratify = y
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=req.test_size, random_state=req.random_state, stratify=stratify,
    )

    pipeline = Pipeline([
        ("prep", build_preprocessor(req.features)),
        ("model", spec.build(req.task, params)),
    ])
    t0 = time.perf_counter()
    pipeline.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - t0
    y_pred = pipeline.predict(X_te)

    if req.task == "classification":
        m = _classification_metrics(list(y_te), [str(v) for v in y_pred])
    else:
        m = _regression_metrics(y_te, y_pred)
    m.update(train_rows=len(X_tr), test_rows=len(X_te), fit_seconds=round(fit_seconds, 3))

    name = req.name or f"{spec.label.get('en', spec.key)} · {req.target}"
    with ws.db() as con:
        cur = con.execute(
            "INSERT INTO models(name, algorithm, task, dataset_id, dataset_name, target,"
            " features, params, metrics, file, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)",
            (name, req.algorithm, req.task, ds["id"], ds["name"], req.target,
             json.dumps(req.features), json.dumps(params), json.dumps(m), _now()),
        )
        model_id = cur.lastrowid
        file_name = f"model_{model_id}.joblib"
        joblib.dump(pipeline, ws.models_dir / file_name)
        con.execute("UPDATE models SET file=? WHERE id=?", (file_name, model_id))
    return get_model(ws, model_id)


# --------------------------------------------------------------------------- #
# Modelos guardados
# --------------------------------------------------------------------------- #
def _record(row) -> dict:
    d = dict(row)
    for k in ("features", "params", "metrics"):
        d[k] = json.loads(d[k])
    return d


def list_models(ws: Workspace) -> list[dict]:
    with ws.db() as con:
        rows = con.execute("SELECT * FROM models ORDER BY id DESC").fetchall()
    return [_record(r) for r in rows]


def get_model(ws: Workspace, model_id: int) -> dict:
    with ws.db() as con:
        row = con.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
    if row is None:
        raise CoreError("model_not_found", f"Model {model_id} not found", status=404)
    return _record(row)


def delete_model(ws: Workspace, model_id: int) -> None:
    m = get_model(ws, model_id)
    (ws.models_dir / m["file"]).unlink(missing_ok=True)
    with ws.db() as con:
        con.execute("DELETE FROM models WHERE id=?", (model_id,))


def predict(ws: Workspace, model_id: int, rows: list[dict]) -> list[dict]:
    """Predice para una o varias filas {columna: valor}."""
    m = get_model(ws, model_id)
    if not rows:
        return []
    pipeline = joblib.load(ws.models_dir / m["file"])
    X = prepare_frame(pd.DataFrame(rows), m["features"])
    preds = pipeline.predict(X)
    out = [{"prediction": p.item() if hasattr(p, "item") else p} for p in preds]
    if m["task"] == "classification" and hasattr(pipeline, "predict_proba"):
        classes = [str(c) for c in pipeline.classes_]
        for item, probs in zip(out, pipeline.predict_proba(X)):
            item["probabilities"] = {c: float(p) for c, p in zip(classes, probs)}
    return out

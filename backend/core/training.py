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

from . import datasets, insights, models
from .curves import FitContext
from .errors import CoreError
from .models.registry import Param, resolve
from .preprocessing import build_preprocessor, prepare_frame, validate_features
from .workspace import Workspace

MIN_ROWS = 5

# Opciones avanzadas comunes a todos los modelos: datos, curva y preprocesado.
GENERAL_ADVANCED = [
    Param("random_state", "int", 42, group="data", min=0, max=2**31 - 1,
          label={"es": "Semilla aleatoria", "en": "Random seed"},
          help={"es": "Misma semilla = mismo resultado al repetir.",
                "en": "Same seed = same result when repeated."}),
    Param("stratify", "bool", True, group="data",
          label={"es": "Estratificar la separación", "en": "Stratified split"},
          help={"es": "Mantiene la proporción de clases en entrenamiento y evaluación.",
                "en": "Keeps class proportions in train and evaluation."}),
    Param("max_rows", "int", None, group="data", nullable=True, min=10, max=1_000_000_000,
          label={"es": "Máximo de filas a usar", "en": "Max rows to use"},
          help={"es": "Vacío = todas. Útil para probar rápido con datasets grandes.",
                "en": "Empty = all. Handy for quick tries on large datasets."}),
    Param("curve_points", "int", 6, group="curve", min=2, max=30,
          label={"es": "Puntos de la curva", "en": "Curve points"},
          help={"es": "Solo en modelos sin épocas ni árboles (curva por cantidad de datos). Más puntos = más detalle pero más lento.",
                "en": "Only for models without epochs or trees (data-size curve). More points = finer but slower."}),
    Param("scale_numeric", "bool", True, group="columns",
          label={"es": "Estandarizar columnas numéricas", "en": "Standardize numeric columns"}),
    Param("onehot_min_frequency", "int", None, group="columns", nullable=True, min=1, max=1_000_000,
          label={"es": "Frecuencia mínima de una categoría", "en": "Min category frequency"},
          help={"es": "Las categorías más raras se agrupan. Vacío = no agrupar.",
                "en": "Rarer categories are grouped. Empty = no grouping."}),
    Param("tfidf_max_features", "int", 20_000, group="text", min=10, max=1_000_000,
          label={"es": "Vocabulario máximo", "en": "Max vocabulary"}),
    Param("ngram_max", "int", 2, group="text", min=1, max=4,
          label={"es": "N-gramas hasta", "en": "N-grams up to"},
          help={"es": "1 = palabras sueltas, 2 = también parejas de palabras...",
                "en": "1 = single words, 2 = also word pairs..."}),
    Param("tfidf_min_df", "int", 1, group="text", min=1, max=1_000_000,
          label={"es": "Apariciones mínimas de una palabra",
                 "en": "Min occurrences of a word"}),
]
PREPROCESS_KEYS = ("scale_numeric", "onehot_min_frequency", "tfidf_max_features",
                   "ngram_max", "tfidf_min_df")


def general_options() -> list[dict]:
    from dataclasses import asdict
    return [asdict(p) for p in GENERAL_ADVANCED]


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
    # Modo avanzado: {"general": {...}, "model": {...}}; vacío = valores por defecto.
    advanced: dict[str, Any] = field(default_factory=dict)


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


def train(ws: Workspace, req: TrainRequest,
          on_point=lambda point, progress, x_axis: None, should_stop=lambda: False) -> dict:
    """Entrena y guarda un modelo.

    `on_point(point, progress, x_axis)` se llama en cada punto de la curva (para la
    barra de progreso y la gráfica en vivo). `should_stop()` permite cancelar.
    """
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
    general = resolve(GENERAL_ADVANCED, (req.advanced or {}).get("general"))
    model_adv = spec.resolve_advanced((req.advanced or {}).get("model"))
    seed = general["random_state"]
    ds = datasets.get_dataset(ws, req.dataset_id)

    df = datasets.load_frame(ws, req.dataset_id, [req.target, *req.features])
    y = df[req.target]
    if req.task == "regression":
        y = pd.to_numeric(y, errors="coerce")
    rows_loaded = len(df)
    keep = y.notna()
    df, y = df[keep], y[keep]
    if general["max_rows"] and len(df) > general["max_rows"]:
        df = df.sample(general["max_rows"], random_state=seed)
        y = y.loc[df.index]
    if req.task == "classification":
        y = y.astype(str)
    if len(df) < MIN_ROWS:
        raise CoreError("too_few_rows", f"Need at least {MIN_ROWS} rows with a target value",
                        min_rows=MIN_ROWS)
    if req.task == "classification" and y.nunique() < 2:
        raise CoreError("single_class", "The target needs at least two different classes")

    X = prepare_frame(df, req.features)
    stratify = None
    if (req.task == "classification" and general["stratify"]
            and y.value_counts().min() >= 2):
        stratify = y
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=req.test_size, random_state=seed, stratify=stratify,
    )

    t0 = time.perf_counter()
    try:
        # 1) Preprocesado: se ajusta solo con los datos de entrenamiento.
        prep = build_preprocessor(req.features, {k: general[k] for k in PREPROCESS_KEYS})
        Xt_tr = prep.fit_transform(X_tr)
        Xt_te = prep.transform(X_te)
        # 2) Modelo: el registro decide cómo entrenarlo paso a paso.
        ctx = FitContext(
            task=req.task, X_train=Xt_tr, y_train=np.asarray(y_tr), X_val=Xt_te,
            y_val=np.asarray(y_te), curve_points=general["curve_points"], random_state=seed,
            on_point=on_point, should_stop=should_stop,
        )
        estimator = spec.fit(ctx, params, {**model_adv, "random_state": seed})
    except CoreError:
        raise
    except (ValueError, TypeError) as exc:
        raise CoreError("fit_failed", f"Training failed: {exc}") from exc
    fit_seconds = time.perf_counter() - t0
    pipeline = Pipeline([("prep", prep), ("model", estimator)])
    y_pred = pipeline.predict(X_te)

    if req.task == "classification":
        m = _classification_metrics(list(y_te), [str(v) for v in y_pred])
        m["classes"] = [str(c) for c in estimator.classes_]
    else:
        m = _regression_metrics(y_te, y_pred)
    m.update(train_rows=len(X_tr), test_rows=len(X_te), fit_seconds=round(fit_seconds, 3),
             test_size=req.test_size)

    insight = insights.compute(
        task=req.task, features=req.features, X=X, y=y, X_tr=X_tr, y_tr=y_tr, X_te=X_te,
        y_te=y_te, pipeline=pipeline, rows_loaded=rows_loaded,
        rows_dropped=int((~keep).sum()), seed=seed,
    )

    name = req.name or f"{spec.label.get('en', spec.key)} · {req.target}"
    advanced = {"general": general, "model": model_adv}
    with ws.db() as con:
        cur = con.execute(
            "INSERT INTO models(name, algorithm, task, dataset_id, dataset_name, target,"
            " features, params, metrics, file, created_at, advanced, history, insights)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?)",
            (name, req.algorithm, req.task, ds["id"], ds["name"], req.target,
             json.dumps(req.features), json.dumps(params), json.dumps(m), _now(),
             json.dumps(advanced), json.dumps(ctx.history), json.dumps(insight, default=str)),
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
    for k in ("features", "params", "metrics", "advanced", "history", "label_names", "insights"):
        d[k] = json.loads(d[k])
    if not d["history"]:
        d["history"] = None  # modelos entrenados antes de existir la curva
    if d["task"] == "classification" and "classes" not in d["metrics"]:
        d["metrics"]["classes"] = d["metrics"].get("confusion_matrix", {}).get("labels", [])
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


def set_label_names(ws: Workspace, model_id: int, names: dict[str, str]) -> dict:
    """Nombres legibles para las clases, p. ej. {"1": "ataque", "0": "normal"}."""
    m = get_model(ws, model_id)
    if m["task"] != "classification":
        raise CoreError("labels_need_classification",
                        "Class names only apply to classification models")
    classes = set(m["metrics"]["classes"])
    clean = {str(k): str(v).strip() for k, v in names.items() if str(v).strip()}
    unknown = [k for k in clean if k not in classes]
    if unknown:
        raise CoreError("unknown_class", f"Unknown class(es): {', '.join(unknown)}")
    with ws.db() as con:
        con.execute("UPDATE models SET label_names=? WHERE id=?", (json.dumps(clean), model_id))
    return get_model(ws, model_id)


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
    if m["task"] == "classification":
        names = m["label_names"]
        for item in out:
            item["prediction"] = str(item["prediction"])
            item["label"] = names.get(item["prediction"])
        if hasattr(pipeline, "predict_proba"):
            classes = [str(c) for c in pipeline.classes_]
            for item, probs in zip(out, pipeline.predict_proba(X)):
                item["probabilities"] = {c: float(p) for c, p in zip(classes, probs)}
    return out

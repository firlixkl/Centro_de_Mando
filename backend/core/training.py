"""Entrenar, evaluar, guardar, listar, borrar y probar modelos."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import datasets, evaluation, insights, models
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
    # Evaluación (siempre visible en la interfaz)
    metric: str | None = None          # métrica principal; None = F1 macro / R²
    cv_folds: int = 0                  # 0 = sin validación cruzada
    fixed_test: bool = True            # examen fijo por dataset
    group_id: int | None = None        # añadir el modelo a este grupo


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    metric = evaluation.check_metric(req.task, req.metric)
    if req.group_id:
        from . import groups
        groups.get_group(ws, req.group_id)  # que exista antes de entrenar
    if req.cv_folds and not 2 <= req.cv_folds <= 20:
        raise CoreError("invalid_cv", "Cross-validation folds must be between 2 and 20")
    params = spec.resolve_params(req.params)
    general = resolve(GENERAL_ADVANCED, (req.advanced or {}).get("general"))
    model_adv = spec.resolve_advanced((req.advanced or {}).get("model"))
    seed = general["random_state"]
    ds = datasets.get_dataset(ws, req.dataset_id)

    df = datasets.load_frame(ws, req.dataset_id, [req.target, *req.features], rowid_index=True)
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
        y = evaluation.class_labels(y)
    if len(df) < MIN_ROWS:
        raise CoreError("too_few_rows", f"Need at least {MIN_ROWS} rows with a target value",
                        min_rows=MIN_ROWS)
    if req.task == "classification" and y.nunique() < 2:
        raise CoreError("single_class", "The target needs at least two different classes")

    X = prepare_frame(df, req.features)
    split = "random"
    if req.fixed_test:
        # Examen fijo: las mismas filas de evaluación para todo modelo de este dataset.
        is_test = evaluation.fixed_test_mask(X.index, req.test_size)
        ok = 0 < is_test.sum() < len(X)
        if ok and req.task == "classification":
            ok = y[~is_test].nunique() >= 2
        if ok:
            X_tr, X_te, y_tr, y_te = X[~is_test], X[is_test], y[~is_test], y[is_test]
            split = "fixed"
    if split == "random":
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

    m = evaluation.compute_metrics(req.task, y_te, y_pred)
    if req.task == "classification":
        m["classes"] = [str(c) for c in estimator.classes_]
    m.update(train_rows=len(X_tr), test_rows=len(X_te), fit_seconds=round(fit_seconds, 3),
             test_size=req.test_size, primary=metric, split=split)

    if req.cv_folds:
        # Validación cruzada: k entrenamientos más, sobre todas las filas usadas.
        prep_opts = {k: general[k] for k in PREPROCESS_KEYS}
        adv_seed = {**model_adv, "random_state": seed,
                    "n_rows": int(len(X) * (1 - 1 / req.cv_folds))}
        try:
            m["cv"] = evaluation.cross_validate(
                req.task, X, y, req.cv_folds, seed,
                lambda: Pipeline([("prep", build_preprocessor(req.features, prep_opts)),
                                  ("model", spec.cv_estimator(req.task, params, adv_seed))]),
                should_stop)
        except CoreError:
            raise
        except (ValueError, TypeError) as exc:
            raise CoreError("fit_failed", f"Cross-validation failed: {exc}") from exc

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
            " features, params, metrics, file, created_at, advanced, history, insights, request)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?)",
            (name, req.algorithm, req.task, ds["id"], ds["name"], req.target,
             json.dumps(req.features), json.dumps(params), json.dumps(m), _now(),
             json.dumps(advanced), json.dumps(ctx.history), json.dumps(insight, default=str),
             json.dumps({**asdict(req), "name": req.name})),
        )
        model_id = cur.lastrowid
        file_name = f"model_{model_id}.joblib"
        joblib.dump(pipeline, ws.models_dir / file_name)
        con.execute("UPDATE models SET file=? WHERE id=?", (file_name, model_id))
    if req.task == "classification" and hasattr(pipeline, "predict_proba"):
        # Lo necesario para mover el umbral después sin reentrenar.
        np.savez_compressed(_eval_path(ws, model_id), y_true=np.asarray(y_te, dtype=str),
                            proba=pipeline.predict_proba(X_te),
                            classes=np.asarray(m["classes"], dtype=str))
    if req.group_id:
        from . import groups
        groups.add_models(ws, req.group_id, [model_id])
    return get_model(ws, model_id)


def _eval_path(ws: Workspace, model_id: int):
    return ws.models_dir / f"model_{model_id}_eval.npz"


# --------------------------------------------------------------------------- #
# Modelos guardados
# --------------------------------------------------------------------------- #
def _record(row) -> dict:
    d = dict(row)
    for k in ("features", "params", "metrics", "advanced", "history", "label_names", "insights",
              "request", "threshold"):
        d[k] = json.loads(d[k])
    if not d["history"]:
        d["history"] = None  # modelos entrenados antes de existir la curva
    d["metrics"].setdefault("primary", evaluation.default_metric(d["task"]))
    d["metrics"].setdefault("split", "random")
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
    _eval_path(ws, model_id).unlink(missing_ok=True)
    with ws.db() as con:
        con.execute("DELETE FROM models WHERE id=?", (model_id,))
        con.execute("DELETE FROM group_models WHERE model_id=?", (model_id,))
        con.execute("DELETE FROM evaluations WHERE model_id=?", (model_id,))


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
        if hasattr(pipeline, "predict_proba"):
            classes = [str(c) for c in pipeline.classes_]
            proba = pipeline.predict_proba(X)
            custom = evaluation.apply_threshold(proba, classes, m["threshold"])
            for i, (item, probs) in enumerate(zip(out, proba)):
                item["probabilities"] = {c: float(p) for c, p in zip(classes, probs)}
                if custom is not None:
                    item["prediction"] = custom[i]
        for item in out:
            item["prediction"] = str(item["prediction"])
            item["label"] = names.get(item["prediction"])
    return out


# --------------------------------------------------------------------------- #
# Umbral de decisión, evaluación con otros datasets y reentreno
# --------------------------------------------------------------------------- #
def threshold_info(ws: Workspace, model_id: int, positive: str | None = None) -> dict:
    m = get_model(ws, model_id)
    path = _eval_path(ws, model_id)
    if m["task"] != "classification" or len(m["metrics"].get("classes", [])) != 2:
        raise CoreError("threshold_binary_only", "The threshold only applies to two-class models")
    if not path.exists():
        raise CoreError("threshold_needs_retrain", "Retrain this model to adjust its threshold")
    data = np.load(path)
    classes = [str(c) for c in data["classes"]]
    current = m["threshold"]
    positive = positive or (current or {}).get("positive") or classes[1]
    curve = evaluation.threshold_curve(data["y_true"], data["proba"], classes, positive)
    return {**curve, "current": current}


def set_threshold(ws: Workspace, model_id: int, positive: str | None,
                  threshold: float | None) -> dict:
    """Guarda el umbral (None = volver al de por defecto, 0,5)."""
    info = threshold_info(ws, model_id, positive)
    value = None
    if threshold is not None:
        if not 0 <= threshold <= 1:
            raise CoreError("invalid_threshold", "The threshold must be between 0 and 1")
        value = {"positive": info["positive"], "threshold": round(float(threshold), 4)}
    with ws.db() as con:
        con.execute("UPDATE models SET threshold=? WHERE id=?", (json.dumps(value), model_id))
    return get_model(ws, model_id)


def evaluate_on_dataset(ws: Workspace, model_id: int, dataset_id: int) -> dict:
    """Prueba un modelo ya entrenado con todas las filas de otro dataset."""
    m = get_model(ws, model_id)
    ds = datasets.get_dataset(ws, dataset_id)
    needed = [m["target"], *m["features"]]
    missing = [c for c in needed if c not in ds["columns"]]
    if missing:
        raise CoreError("eval_missing_columns",
                        f"The dataset lacks column(s): {', '.join(missing)}", columns=missing)
    df = datasets.load_frame(ws, dataset_id, needed)
    y = df[m["target"]]
    if m["task"] == "regression":
        y = pd.to_numeric(y, errors="coerce")
    keep = y.notna()
    df, y = df[keep], y[keep]
    if len(df) == 0:
        raise CoreError("too_few_rows", "No rows with a target value", min_rows=1)
    pipeline = joblib.load(ws.models_dir / m["file"])
    X = prepare_frame(df, m["features"])
    pred = pipeline.predict(X)
    if m["task"] == "classification":
        classes = [str(c) for c in m["metrics"].get("classes", [])]
        y = evaluation.class_labels(y)
        # Modelos antiguos guardaban "1.0": se emparejan por valor numérico.
        by_num = {}
        for c in classes:
            try:
                by_num[float(c)] = c
            except ValueError:
                pass

        def match(v: str) -> str:
            if v in classes:
                return v
            try:
                return by_num.get(float(v), v)
            except ValueError:
                return v
        y = y.map(match)
        if hasattr(pipeline, "predict_proba"):
            custom = evaluation.apply_threshold(pipeline.predict_proba(X),
                                                [str(c) for c in pipeline.classes_], m["threshold"])
            if custom is not None:
                pred = custom
    met = evaluation.compute_metrics(m["task"], y, pred)
    met.update(rows=len(df), dropped=int((~keep).sum()),
               threshold=(m["threshold"] or {}).get("threshold"))
    now = _now()
    with ws.db() as con:
        cur = con.execute(
            "INSERT INTO evaluations(model_id, dataset_id, dataset_name, metrics, created_at)"
            " VALUES (?, ?, ?, ?, ?)", (model_id, dataset_id, ds["name"], json.dumps(met), now))
    return {"id": cur.lastrowid, "model_id": model_id, "dataset_id": dataset_id,
            "dataset_name": ds["name"], "metrics": met, "created_at": now}


def list_evaluations(ws: Workspace, model_id: int) -> list[dict]:
    get_model(ws, model_id)
    with ws.db() as con:
        rows = con.execute("SELECT * FROM evaluations WHERE model_id=? ORDER BY id DESC",
                           (model_id,)).fetchall()
    return [{**dict(r), "metrics": json.loads(r["metrics"])} for r in rows]


def retrain_request(ws: Workspace, model_id: int) -> TrainRequest:
    """La misma petición con la que se entrenó (o la mejor reconstrucción si es antiguo)."""
    m = get_model(ws, model_id)
    if m["dataset_id"] is None:
        raise CoreError("dataset_not_found", "The original dataset no longer exists", status=404)
    r = m["request"] or {
        "dataset_id": m["dataset_id"], "target": m["target"], "features": m["features"],
        "task": m["task"], "algorithm": m["algorithm"], "params": m["params"],
        "test_size": m["metrics"].get("test_size", 0.2), "advanced": m["advanced"] or {},
    }
    known = {f for f in TrainRequest.__dataclass_fields__}
    req = TrainRequest(**{k: v for k, v in r.items() if k in known})
    req.name = m["name"]
    return req

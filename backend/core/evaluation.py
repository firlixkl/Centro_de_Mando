"""Medir bien: métricas, examen fijo, validación cruzada, umbral y otros datasets.

- Métricas: clasificación (F1 macro por defecto) y regresión (R² por defecto).
- Examen fijo por dataset: las filas de evaluación se eligen a partir del id
  de cada fila, no al azar. Así todos los modelos de un mismo dataset (con el
  mismo % de evaluación) se examinan con exactamente las mismas filas.
- Validación cruzada: entrena k veces con k particiones distintas y da la
  media ± desviación. Dice cuánto te puedes fiar de la cifra.
- Umbral de decisión: en clasificación binaria, a partir de qué probabilidad
  se dice «sí». Se calcula sobre las filas de evaluación guardadas.
- Evaluar con otro dataset: usar un modelo ya entrenado sobre datos nuevos.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from .errors import CoreError

CLASSIFICATION_METRICS = ["f1_macro", "accuracy", "balanced_accuracy",
                          "precision_macro", "recall_macro"]
REGRESSION_METRICS = ["r2", "mae", "rmse"]
LOWER_IS_BETTER = {"mae", "rmse"}


def default_metric(task: str) -> str:
    return "f1_macro" if task == "classification" else "r2"


def check_metric(task: str, metric: str | None) -> str:
    metric = metric or default_metric(task)
    allowed = CLASSIFICATION_METRICS if task == "classification" else REGRESSION_METRICS
    if metric not in allowed:
        raise CoreError("invalid_metric", f"Invalid metric for {task}: {metric}")
    return metric


# --------------------------------------------------------------------------- #
def class_labels(y: pd.Series) -> pd.Series:
    """Etiquetas de clase como texto. 1.0 -> "1" si todas son números enteros."""
    num = pd.to_numeric(y, errors="coerce")
    if num.notna().all() and (num % 1 == 0).all():
        return num.astype("int64").astype(str)
    return y.astype(str)


def classification_metrics(y_true, y_pred) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_pred)),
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


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "r2": float(skm.r2_score(y_true, y_pred)),
        "mae": float(skm.mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(skm.mean_squared_error(y_true, y_pred))),
    }


def compute_metrics(task: str, y_true, y_pred) -> dict:
    if task == "classification":
        return classification_metrics(list(y_true), [str(v) for v in y_pred])
    return regression_metrics(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float))


# --------------------------------------------------------------------------- #
def fixed_test_mask(rowids: pd.Index, test_size: float) -> np.ndarray:
    """True = fila de evaluación. Depende solo del id de la fila (hash estable)."""
    ids = np.asarray(rowids, dtype=np.uint64)
    h = (ids * np.uint64(2654435761)) % np.uint64(2**32)
    return (h.astype(np.float64) / 2**32) < test_size


def cross_validate(task: str, X: pd.DataFrame, y: pd.Series, folds: int, seed: int,
                   make_pipeline: Callable[[], Pipeline],
                   should_stop: Callable[[], bool] = lambda: False) -> dict:
    """Validación cruzada sobre todas las filas usadas. Media ± desviación."""
    if task == "classification" and y.value_counts().min() >= folds:
        splitter: Any = StratifiedKFold(folds, shuffle=True, random_state=seed)
    else:
        splitter = KFold(folds, shuffle=True, random_state=seed)
    per_fold: list[dict] = []
    for tr, te in splitter.split(X, y):
        if should_stop():
            raise CoreError("cancelled", "Training cancelled by the user", status=409)
        pipe = make_pipeline()
        pipe.fit(X.iloc[tr], np.asarray(y)[tr])
        m = compute_metrics(task, np.asarray(y)[te], pipe.predict(X.iloc[te]))
        m.pop("confusion_matrix", None)
        per_fold.append(m)
    keys = per_fold[0].keys()
    return {
        "folds": folds,
        "metrics": {k: {"mean": float(np.mean([f[k] for f in per_fold])),
                        "std": float(np.std([f[k] for f in per_fold])),
                        "values": [round(float(f[k]), 4) for f in per_fold]} for k in keys},
    }


# --------------------------------------------------------------------------- #
def threshold_curve(y_true: np.ndarray, proba: np.ndarray, classes: list[str],
                    positive: str) -> dict:
    """Para cada umbral 0,00…1,00: aciertos y errores si «positive» se elige
    cuando su probabilidad es ≥ umbral."""
    if positive not in classes:
        raise CoreError("unknown_class", f"Unknown class: {positive}")
    scores = proba[:, classes.index(positive)]
    is_pos = np.asarray(y_true) == positive
    points = []
    for t in np.round(np.linspace(0, 1, 101), 2):
        pred = scores >= t
        tp = int((pred & is_pos).sum())
        fp = int((pred & ~is_pos).sum())
        fn = int((~pred & is_pos).sum())
        tn = int((~pred & ~is_pos).sum())
        points.append({"t": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    other = next(c for c in classes if c != positive)
    return {"positive": positive, "negative": other, "points": points,
            "auc": float(skm.roc_auc_score(is_pos, scores)) if 0 < is_pos.sum() < len(is_pos) else None}


def apply_threshold(proba: np.ndarray, classes: list[str], threshold: dict | None) -> np.ndarray | None:
    """Predicciones con umbral propio (solo binaria). None = usar las del modelo."""
    if not threshold or len(classes) != 2:
        return None
    pos = threshold["positive"]
    other = next(c for c in classes if c != pos)
    scores = proba[:, classes.index(pos)]
    return np.where(scores >= threshold["threshold"], pos, other)

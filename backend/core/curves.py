"""Formas de entrenar "paso a paso" para poder dibujar la curva de aprendizaje.

Los modelos clásicos de scikit-learn se entrenan de una vez, sin épocas. Para
que la curva sea real (no inventada) hay tres estrategias:

- data_size_curve:  entrena con el 10 %, 20 %... 100 % de los datos y mide.
                    Sirve para cualquier modelo. Eje X = filas usadas.
- sgd_curve:        descenso de gradiente por lotes (mini-batches) y épocas.
                    Aquí sí existen tamaño de lote, épocas y tasa de aprendizaje.
- forest_curve:     añade árboles de N en N a un random forest. Eje X = árboles.

Todas reciben un FitContext con los datos ya transformados en números,
informan de cada punto y devuelven el estimador final entrenado.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.utils.class_weight import compute_sample_weight

from .errors import CoreError

SCORE_SAMPLE = 20_000  # filas máximas usadas para medir cada punto (rapidez)


@dataclass
class FitContext:
    task: str
    X_train: Any
    y_train: np.ndarray
    X_val: Any
    y_val: np.ndarray
    curve_points: int = 6
    random_state: int = 42
    on_point: Callable[[dict, float, str], None] = lambda point, progress, x_axis: None
    should_stop: Callable[[], bool] = lambda: False
    history: dict = field(default_factory=dict)

    def start(self, x_axis: str) -> None:
        self.history = {
            "x_axis": x_axis,  # rows | epochs | trees
            "metric": "accuracy" if self.task == "classification" else "r2",
            "points": [],
        }

    def add(self, point: dict, progress: float) -> None:
        self.history["points"].append(point)
        self.on_point(point, progress, self.history["x_axis"])
        if self.should_stop():
            raise CoreError("cancelled", "Training cancelled by the user", status=409)

    def sample(self, X, y):
        if len(y) <= SCORE_SAMPLE:
            return X, y
        idx = np.random.default_rng(0).choice(len(y), SCORE_SAMPLE, replace=False)
        return X[idx], y[idx]


def _score(est, X, y) -> float:
    return float(est.score(X, y))


def _points(ctx: FitContext, est, x) -> dict:
    Xs, ys = ctx.sample(ctx.X_train, ctx.y_train)
    return {"x": x, "train_score": _score(est, Xs, ys),
            "val_score": _score(est, ctx.X_val, ctx.y_val)}


# --------------------------------------------------------------------------- #
def data_size_curve(estimator, ctx: FitContext):
    """Curva por cantidad de datos. El último punto es el modelo final."""
    ctx.start("rows")
    n = len(ctx.y_train)
    order = np.random.default_rng(ctx.random_state).permutation(n)
    fracs = np.linspace(1 / ctx.curve_points, 1.0, ctx.curve_points)
    total_cost, done = fracs.sum(), 0.0
    final = None
    for frac in fracs:
        size = max(2, int(round(frac * n)))
        idx = order[:size]
        y_sub = ctx.y_train[idx]
        done += frac
        if ctx.task == "classification" and len(np.unique(y_sub)) < 2 and frac < 1:
            continue  # con una sola clase no se puede entrenar ese punto
        est = clone(estimator)
        est.fit(ctx.X_train[idx], y_sub)
        ctx.add(_points(ctx, est, size), done / total_cost)
        final = est
    return final


# --------------------------------------------------------------------------- #
class ScaledTargetSGD(BaseEstimator, RegressorMixin):
    """Regresor SGD que trabaja con el objetivo estandarizado.

    El descenso de gradiente es muy sensible a la escala: predecir 1 000 € sin
    escalar suele divergir. Esto lo escala por dentro y lo deshace al predecir.
    """

    def __init__(self, model=None, mean: float = 0.0, std: float = 1.0):
        self.model = model
        self.mean = mean
        self.std = std

    def partial_fit(self, X, y, sample_weight=None):
        self.model.partial_fit(X, (np.asarray(y) - self.mean) / self.std,
                               sample_weight=sample_weight)
        return self

    def fit(self, X, y, sample_weight=None):
        return self.partial_fit(X, y, sample_weight)

    def predict(self, X):
        return self.model.predict(X) * self.std + self.mean

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self.model, "coef_")


def sgd_curve(model, ctx: FitContext, epochs: int, batch_size: int, patience: int,
              balanced: bool = False):
    """Entrena por mini-lotes durante varias épocas. Un punto por época."""
    ctx.start("epochs")
    n = len(ctx.y_train)
    rng = np.random.default_rng(ctx.random_state)
    if ctx.task == "regression":
        y = ctx.y_train.astype(float)
        std = float(y.std()) or 1.0
        est = ScaledTargetSGD(model, float(y.mean()), std)
        classes = None
    else:
        est = model
        classes = np.unique(ctx.y_train)
    weights = compute_sample_weight("balanced", ctx.y_train) if balanced else None

    best, since_best = -np.inf, 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            kw = {"sample_weight": weights[idx]} if weights is not None else {}
            if classes is not None:
                est.partial_fit(ctx.X_train[idx], ctx.y_train[idx], classes=classes, **kw)
            else:
                est.partial_fit(ctx.X_train[idx], ctx.y_train[idx], **kw)
        point = _points(ctx, est, epoch)
        Xs, ys = ctx.sample(ctx.X_train, ctx.y_train)
        if classes is not None:
            point["train_loss"] = float(log_loss(ys, est.predict_proba(Xs), labels=classes))
            point["val_loss"] = float(log_loss(ctx.y_val, est.predict_proba(ctx.X_val),
                                               labels=classes))
        else:
            point["train_loss"] = float(mean_squared_error(ys, est.predict(Xs)))
            point["val_loss"] = float(mean_squared_error(ctx.y_val, est.predict(ctx.X_val)))
        # R² por debajo de -1000 = predicciones absurdas: la tasa es demasiado alta.
        if not all(np.isfinite(v) for v in point.values()) or point["val_score"] < -1000:
            raise CoreError("diverged", "Training diverged: try a lower learning rate")
        ctx.add(point, epoch / epochs)
        # Parada temprana: si la validación no mejora en `patience` épocas.
        if patience:
            if point["val_score"] > best + 1e-4:
                best, since_best = point["val_score"], 0
            else:
                since_best += 1
                if since_best >= patience:
                    ctx.history["stopped_early"] = epoch
                    break
    return est


# --------------------------------------------------------------------------- #
def forest_curve(model, ctx: FitContext, total: int, step: int):
    """Añade árboles de `step` en `step` hasta `total` (warm_start)."""
    ctx.start("trees")
    model.set_params(warm_start=True)
    n_trees = 0
    while n_trees < total:
        n_trees = min(total, n_trees + step)
        model.set_params(n_estimators=n_trees)
        model.fit(ctx.X_train, ctx.y_train)
        ctx.add(_points(ctx, model, n_trees), n_trees / total)
    return model

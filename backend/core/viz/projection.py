"""Proyección 3D con PCA: de miles de dimensiones a 3 para poder dibujarlas.

PCA busca las 3 direcciones en las que los puntos están más separados. Lo que
cae cerca en el dibujo, el modelo lo «ve» parecido por dentro.
"""

from __future__ import annotations

import numpy as np

from ..errors import CoreError


def pca3(vectors: list[list[float]]) -> tuple[list[list[float]], list[float]]:
    """Coordenadas 3D de cada vector y % de variación que explica cada eje."""
    if len(vectors) < 2:
        raise CoreError("invalid_param", "Need at least two points to project")
    x = np.asarray(vectors, dtype=np.float64)
    x = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    k = min(3, vt.shape[0])
    coords = x @ vt[:k].T
    if k < 3:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 3 - k))])
    var = (s ** 2) / max(float((s ** 2).sum()), 1e-12)
    explained = [round(float(v), 4) for v in list(var[:k]) + [0.0] * (3 - k)]
    scale = float(np.abs(coords).max()) or 1.0
    return [[round(float(v) / scale, 4) for v in row] for row in coords], explained

"""Convierte columnas de cualquier tipo en números que un modelo entiende.

- numeric:     rellena vacíos con la mediana y estandariza.
- categorical: one-hot (una columna 0/1 por categoría).
- text:        TF-IDF (cada palabra relevante pasa a ser una columna con peso).

El preprocesado va dentro del mismo Pipeline que el modelo, así que al
predecir se aplica exactamente la misma transformación que al entrenar.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .datasets import KINDS
from .errors import CoreError

TFIDF_MAX_FEATURES = 20_000
MISSING = "__missing__"


def validate_features(features: dict[str, str]) -> None:
    if not features:
        raise CoreError("no_features", "Select at least one input column")
    bad = {c: k for c, k in features.items() if k not in KINDS}
    if bad:
        col = next(iter(bad))
        raise CoreError("invalid_kind", f"Invalid kind for {col}: {bad[col]}", column=col)


def prepare_frame(df: pd.DataFrame, features: dict[str, str]) -> pd.DataFrame:
    """Normaliza los tipos de las columnas de entrada (entrenar y predecir)."""
    out = pd.DataFrame(index=df.index)
    for col, kind in features.items():
        s = df[col] if col in df else pd.Series([None] * len(df), index=df.index)
        if kind == "numeric":
            out[col] = pd.to_numeric(s, errors="coerce").astype(float)
        elif kind == "categorical":
            out[col] = s.map(lambda v: MISSING if v is None or v != v else str(v)).astype(object)
        else:
            out[col] = s.map(lambda v: "" if v is None or v != v else str(v)).astype(object)
    return out


def build_preprocessor(features: dict[str, str], options: dict | None = None) -> ColumnTransformer:
    """`options` viene del modo avanzado (ver training.GENERAL_ADVANCED)."""
    o = {"scale_numeric": True, "tfidf_max_features": TFIDF_MAX_FEATURES,
         "ngram_max": 2, "tfidf_min_df": 1, "onehot_min_frequency": None, **(options or {})}
    numeric = [c for c, k in features.items() if k == "numeric"]
    categorical = [c for c, k in features.items() if k == "categorical"]
    text = [c for c, k in features.items() if k == "text"]

    transformers = []
    if numeric:
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if o["scale_numeric"]:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if categorical:
        transformers.append(("cat", OneHotEncoder(
            handle_unknown="infrequent_if_exist" if o["onehot_min_frequency"] else "ignore",
            min_frequency=o["onehot_min_frequency"],
        ), categorical))
    for col in text:
        # Un vectorizador por columna de texto (recibe la columna como 1D).
        transformers.append((f"txt_{col}", TfidfVectorizer(
            max_features=o["tfidf_max_features"], ngram_range=(1, o["ngram_max"]),
            min_df=o["tfidf_min_df"], sublinear_tf=True,
        ), col))
    return ColumnTransformer(transformers, sparse_threshold=0.3)

"""Limpieza de datos: diagnosticar un dataset y dejarlo en condiciones.

Dos pasos:
- quality():  cuenta problemas (duplicados, contradicciones, vacíos, espacios,
              valores que deberían ser números y no lo son).
- clean():    aplica las operaciones elegidas, en este orden:
                1. quitar columnas
                2. quitar espacios sobrantes (y "" pasa a vacío)
                3. quitar filas totalmente vacías
                4. convertir tipos (a número o a texto)
                5. tratar vacíos por columna (quitar fila o rellenar)
                6. resolver contradicciones (mismas entradas, distinta etiqueta)
                7. quitar duplicados exactos
              Devuelve cuántas filas o celdas cambió cada paso. Con dry_run no
              guarda nada (vista previa). Por defecto crea un dataset nuevo,
              así el original queda intacto.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import datasets
from .errors import CoreError
from .workspace import Workspace

FILL_ACTIONS = ("keep", "drop_rows", "value", "mean", "median", "mode")
CASTS = ("keep", "number", "text")


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _conflicts(df: pd.DataFrame, target: str) -> tuple[pd.Series, pd.Series]:
    """Máscara de filas en grupos contradictorios y clave de grupo de cada fila."""
    inputs = [c for c in df.columns if c != target]
    if not inputs:
        return pd.Series(False, index=df.index), pd.Series(0, index=df.index)
    key = pd.util.hash_pandas_object(df[inputs], index=False)
    key.index = df.index
    labels = df[target].astype(str)
    n_labels = labels.groupby(key).transform("nunique")
    return n_labels > 1, key


def quality(ws: Workspace, ds_id: int, target: str | None = None) -> dict:
    ds = datasets.get_dataset(ws, ds_id)
    df = datasets.load_frame(ws, ds_id)
    n = len(df)
    cols = []
    for c in ds["columns"]:
        s = df[c]
        text = s[s.notna()].astype(str) if _is_text(s) else None
        info: dict[str, Any] = {
            "name": c,
            "kind": datasets.infer_kind(s.head(datasets.PROFILE_SAMPLE_ROWS)),
            "missing": int(s.isna().sum()),
            "empty_strings": int((text.str.strip() == "").sum()) if text is not None else 0,
            "whitespace": int((text != text.str.strip()).sum()) if text is not None else 0,
            "n_unique": int(s.nunique()),
            "numeric": pd.api.types.is_numeric_dtype(s),
        }
        # Texto que casi siempre es número: probablemente hay valores mal escritos.
        if text is not None and len(text):
            as_num = pd.to_numeric(text.str.strip().str.replace(",", ".", regex=False), errors="coerce")
            share = float(as_num.notna().mean())
            info["mostly_numeric"] = share >= 0.8 and share < 1.0
            info["non_numeric_examples"] = (
                text[as_num.isna()].unique()[:5].tolist() if info["mostly_numeric"] else [])
        cols.append(info)
    out = {
        "rows": n,
        "exact_duplicates": int(df.duplicated().sum()),
        "empty_rows": int(df.isna().all(axis=1).sum()),
        "columns": cols,
        "target": target,
    }
    if target:
        if target not in df.columns:
            raise CoreError("unknown_column", f"Unknown column: {target}", columns=[target])
        mask, key = _conflicts(df, target)
        inputs = [c for c in df.columns if c != target]
        out["conflicting_rows"] = int(mask.sum())
        out["conflicting_groups"] = int(key[mask].nunique())
        out["input_duplicates"] = int(df[inputs].duplicated().sum()) if inputs else 0
        # Ejemplos: por cada grupo contradictorio, una fila por etiqueta y cuántas veces sale.
        sub = df[mask].assign(_g=key[mask])
        agg = (sub.groupby(["_g", *df.columns], dropna=False).size().reset_index(name="_n")
               .sort_values(["_g", "_n"], ascending=[True, False]))
        first_groups = agg["_g"].drop_duplicates().head(5)
        out["conflict_examples"] = (
            agg[agg["_g"].isin(first_groups)].drop(columns="_g")
            .replace({np.nan: None}).to_dict("records"))
    return out


def clean(ws: Workspace, ds_id: int, ops: dict, dry_run: bool = True,
          mode: str = "new", name: str | None = None) -> dict:
    ds = datasets.get_dataset(ws, ds_id)
    df = datasets.load_frame(ws, ds_id)
    rows_before = len(df)
    steps: list[dict] = []

    def step(code: str, **params):
        steps.append({"code": code, "params": params})

    col_ops: dict[str, dict] = ops.get("columns", {}) or {}
    unknown = [c for c in col_ops if c not in df.columns]
    if unknown:
        raise CoreError("unknown_column", f"Unknown column(s): {', '.join(unknown)}", columns=unknown)

    # 1. Quitar columnas
    drop_cols = [c for c, o in col_ops.items() if o.get("drop")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        step("drop_columns", columns=drop_cols)

    # 2. Espacios sobrantes; celdas vacías pasan a ser «vacío» de verdad
    if ops.get("trim_whitespace"):
        changed = 0
        for c in df.columns:
            if _is_text(df[c]):
                s = df[c]
                stripped = s.where(s.isna(), s.astype(str).str.strip())
                stripped = stripped.replace("", None)
                changed += int((stripped.fillna("\0") != s.fillna("\0")).sum())
                df[c] = stripped
        step("trim_whitespace", cells=changed)

    # 3. Filas totalmente vacías
    if ops.get("drop_empty_rows"):
        mask = df.isna().all(axis=1)
        df = df[~mask]
        step("drop_empty_rows", rows=int(mask.sum()))

    # 4. Tipos
    for c, o in col_ops.items():
        cast = o.get("cast", "keep")
        if c not in df.columns or cast == "keep":
            continue
        if cast not in CASTS:
            raise CoreError("invalid_clean", f"Invalid cast for {c}: {cast}")
        if cast == "number":
            before = df[c].notna().sum()
            raw = df[c].astype(str).str.strip().str.replace(",", ".", regex=False)
            df[c] = pd.to_numeric(raw.where(df[c].notna()), errors="coerce")
            step("cast_number", column=c, invalid=int(before - df[c].notna().sum()))
        else:
            df[c] = df[c].map(lambda v: None if v is None or v != v else
                              (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)))
            step("cast_text", column=c)

    # 5. Vacíos por columna
    for c, o in col_ops.items():
        action = o.get("fill", "keep")
        if c not in df.columns or action == "keep":
            continue
        if action not in FILL_ACTIONS:
            raise CoreError("invalid_clean", f"Invalid fill for {c}: {action}")
        missing = int(df[c].isna().sum())
        if not missing:
            continue
        if action == "drop_rows":
            df = df[df[c].notna()]
            step("drop_missing", column=c, rows=missing)
            continue
        if action == "value":
            value: Any = o.get("value", "")
            if pd.api.types.is_numeric_dtype(df[c]):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise CoreError("invalid_clean",
                                    f"Column {c} is numeric: fill value must be a number") from None
        elif action in ("mean", "median"):
            if not pd.api.types.is_numeric_dtype(df[c]):
                raise CoreError("invalid_clean", f"Column {c} is not numeric: cannot use {action}")
            value = float(getattr(df[c], action)())
        else:
            modes = df[c].mode(dropna=True)
            if modes.empty:
                continue
            value = modes.iloc[0]
        df[c] = df[c].fillna(value)
        step("fill_missing", column=c, cells=missing, how=action,
             value=value if not isinstance(value, float) else round(value, 4))

    # 6. Contradicciones
    conflict = ops.get("conflicts") or {}
    target = conflict.get("target")
    if target:
        if target not in df.columns:
            raise CoreError("unknown_column", f"Unknown column: {target}", columns=[target])
        how = conflict.get("action", "drop_all")
        mask, key = _conflicts(df, target)
        if how == "keep_majority":
            labels = df[target].astype(str)
            sub = pd.DataFrame({"k": key[mask], "y": labels[mask]})
            counts = sub.groupby(["k", "y"]).size().rename("n").reset_index()
            top = counts.sort_values("n", ascending=False).groupby("k")
            winners = {}
            for k, g in top:
                # Empate entre las más votadas: no hay mayoría, se quitan todas.
                if len(g) > 1 and g["n"].iloc[0] == g["n"].iloc[1]:
                    continue
                winners[k] = g["y"].iloc[0]
            keep = sub.apply(lambda r: winners.get(r["k"]) == r["y"], axis=1)
            drop_idx = keep[~keep].index
        elif how == "drop_all":
            drop_idx = df.index[mask]
        else:
            raise CoreError("invalid_clean", f"Invalid conflict action: {how}")
        df = df.drop(index=drop_idx)
        step("resolve_conflicts", rows=len(drop_idx), how=how, target=target)

    # 7. Duplicados exactos
    if ops.get("drop_exact_duplicates"):
        mask = df.duplicated()
        df = df[~mask]
        step("drop_duplicates", rows=int(mask.sum()))


    result = {
        "rows_before": rows_before, "rows_after": len(df), "columns_after": list(df.columns),
        "steps": steps, "preview": df.head(20).replace({np.nan: None}).to_dict("records"),
    }
    if dry_run:
        return result
    if len(df) == 0:
        raise CoreError("clean_empty", "Cleaning would leave the dataset empty")
    if mode == "replace":
        saved = datasets.replace_frame(ws, ds_id, df)
    elif mode == "new":
        saved = datasets.create_from_frame(ws, df, (name or "").strip() or f"{ds['name']} (limpio)")
    else:
        raise CoreError("invalid_clean", f"Invalid mode: {mode}")
    return {**result, "dataset": saved}

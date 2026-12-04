"""Datasets: importar CSV a SQLite, paginar, editar filas y cargar para entrenar.

Cada dataset es una tabla SQLite propia (`ds_<id>`). Así la vista de datos
solo lee la página que se muestra (LIMIT/OFFSET) y editar una fila es un
UPDATE, aunque el dataset tenga millones de filas.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .errors import CoreError
from .workspace import Workspace

IMPORT_CHUNK_ROWS = 50_000   # filas por bloque al importar (memoria acotada)
PROFILE_SAMPLE_ROWS = 20_000  # filas usadas para deducir el tipo de cada columna
MAX_PAGE_SIZE = 500

# Tipos de columna que entiende el preprocesado.
KINDS = ("numeric", "categorical", "text")


def q(name: str) -> str:
    """Escapa un identificador SQL (nombre de tabla o columna)."""
    return '"' + str(name).replace('"', '""') + '"'


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sniff_separator(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        sample = fh.read(64_000)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _record(row: Any) -> dict:
    d = dict(row)
    d["columns"] = json.loads(d["columns"])
    return d


# --------------------------------------------------------------------------- #
# Alta, listado y borrado
# --------------------------------------------------------------------------- #
def import_csv(ws: Workspace, path: str | Path, name: str) -> dict:
    """Importa un CSV/TSV por bloques. Detecta el separador automáticamente."""
    path = Path(path)
    sep = _sniff_separator(path)
    with ws.db() as con:
        cur = con.execute(
            "INSERT INTO datasets(name, table_name, created_at) VALUES (?, '', ?)",
            (name, _now()),
        )
        ds_id = cur.lastrowid
        table = f"ds_{ds_id}"
        n_rows = 0
        columns: list[str] = []
        try:
            reader = pd.read_csv(
                path, sep=sep, chunksize=IMPORT_CHUNK_ROWS,
                encoding_errors="replace", skipinitialspace=True,
            )
            for chunk in reader:
                chunk.columns = [str(c).strip() for c in chunk.columns]
                if not columns:
                    columns = list(chunk.columns)
                chunk.to_sql(table, con, if_exists="append", index=False)
                n_rows += len(chunk)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise CoreError("invalid_csv", f"Could not read the file: {exc}") from exc
        if not columns:
            raise CoreError("invalid_csv", "The file has no columns")
        if n_rows == 0:
            # Cabecera sin filas: crea la tabla vacía igualmente.
            pd.DataFrame(columns=columns).to_sql(table, con, index=False)
        con.execute(
            "UPDATE datasets SET table_name=?, n_rows=?, columns=? WHERE id=?",
            (table, n_rows, json.dumps(columns), ds_id),
        )
    return get_dataset(ws, ds_id)


def create_from_frame(ws: Workspace, df: pd.DataFrame, name: str) -> dict:
    """Guarda un DataFrame como dataset nuevo (lo usa la limpieza)."""
    with ws.db() as con:
        cur = con.execute(
            "INSERT INTO datasets(name, table_name, created_at) VALUES (?, '', ?)", (name, _now()))
        ds_id = cur.lastrowid
        table = f"ds_{ds_id}"
        df.to_sql(table, con, index=False, chunksize=IMPORT_CHUNK_ROWS)
        con.execute("UPDATE datasets SET table_name=?, n_rows=?, columns=? WHERE id=?",
                    (table, len(df), json.dumps([str(c) for c in df.columns]), ds_id))
    return get_dataset(ws, ds_id)


def replace_frame(ws: Workspace, ds_id: int, df: pd.DataFrame) -> dict:
    """Sustituye el contenido de un dataset existente (mismo id)."""
    ds = get_dataset(ws, ds_id)
    with ws.db() as con:
        con.execute(f"DROP TABLE IF EXISTS {q(ds['table_name'])}")
        df.to_sql(ds["table_name"], con, index=False, chunksize=IMPORT_CHUNK_ROWS)
        con.execute("UPDATE datasets SET n_rows=?, columns=? WHERE id=?",
                    (len(df), json.dumps([str(c) for c in df.columns]), ds_id))
    return get_dataset(ws, ds_id)


def list_datasets(ws: Workspace) -> list[dict]:
    with ws.db() as con:
        rows = con.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
    return [_record(r) for r in rows]


def get_dataset(ws: Workspace, ds_id: int) -> dict:
    with ws.db() as con:
        row = con.execute("SELECT * FROM datasets WHERE id=?", (ds_id,)).fetchone()
    if row is None:
        raise CoreError("dataset_not_found", f"Dataset {ds_id} not found", status=404)
    return _record(row)


def delete_dataset(ws: Workspace, ds_id: int) -> None:
    ds = get_dataset(ws, ds_id)
    with ws.db() as con:
        con.execute(f"DROP TABLE IF EXISTS {q(ds['table_name'])}")
        con.execute("DELETE FROM datasets WHERE id=?", (ds_id,))


# --------------------------------------------------------------------------- #
# Filas: ver, editar, añadir, borrar
# --------------------------------------------------------------------------- #
def get_rows(ws: Workspace, ds_id: int, offset: int = 0, limit: int = 50) -> dict:
    ds = get_dataset(ws, ds_id)
    limit = max(1, min(int(limit), MAX_PAGE_SIZE))
    offset = max(0, int(offset))
    with ws.db() as con:
        rows = con.execute(
            f"SELECT rowid AS _rowid, * FROM {q(ds['table_name'])} "
            "ORDER BY rowid LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    return {
        "columns": ds["columns"],
        "rows": [dict(r) for r in rows],
        "total": ds["n_rows"],
        "offset": offset,
        "limit": limit,
    }


def _clean_values(ds: dict, values: dict) -> dict:
    unknown = [c for c in values if c not in ds["columns"]]
    if unknown:
        raise CoreError("unknown_column", f"Unknown column(s): {', '.join(unknown)}",
                        columns=unknown)
    # Cadena vacía = valor ausente. SQLite convierte "3.5" a número si la
    # columna es numérica, así que no hace falta tipar aquí.
    return {c: (None if v == "" else v) for c, v in values.items()}


def add_row(ws: Workspace, ds_id: int, values: dict) -> int:
    ds = get_dataset(ws, ds_id)
    vals = _clean_values(ds, values)
    with ws.db() as con:
        if vals:
            cols = ", ".join(q(c) for c in vals)
            marks = ", ".join("?" for _ in vals)
            cur = con.execute(
                f"INSERT INTO {q(ds['table_name'])} ({cols}) VALUES ({marks})",
                list(vals.values()),
            )
        else:
            cur = con.execute(f"INSERT INTO {q(ds['table_name'])} DEFAULT VALUES")
        con.execute("UPDATE datasets SET n_rows = n_rows + 1 WHERE id=?", (ds_id,))
        return cur.lastrowid


def update_row(ws: Workspace, ds_id: int, rowid: int, values: dict) -> None:
    ds = get_dataset(ws, ds_id)
    vals = _clean_values(ds, values)
    if not vals:
        return
    sets = ", ".join(f"{q(c)} = ?" for c in vals)
    with ws.db() as con:
        cur = con.execute(
            f"UPDATE {q(ds['table_name'])} SET {sets} WHERE rowid = ?",
            [*vals.values(), rowid],
        )
        if cur.rowcount == 0:
            raise CoreError("row_not_found", f"Row {rowid} not found", status=404)


def delete_row(ws: Workspace, ds_id: int, rowid: int) -> None:
    ds = get_dataset(ws, ds_id)
    with ws.db() as con:
        cur = con.execute(f"DELETE FROM {q(ds['table_name'])} WHERE rowid = ?", (rowid,))
        if cur.rowcount == 0:
            raise CoreError("row_not_found", f"Row {rowid} not found", status=404)
        con.execute("UPDATE datasets SET n_rows = n_rows - 1 WHERE id=?", (ds_id,))


# --------------------------------------------------------------------------- #
# Perfil de columnas y carga para entrenar
# --------------------------------------------------------------------------- #
def infer_kind(series: pd.Series) -> str:
    """Deduce si una columna es numérica, categórica o texto libre."""
    s = series.dropna()
    if s.empty:
        return "categorical"
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    as_num = pd.to_numeric(s, errors="coerce")
    if as_num.notna().mean() >= 0.95:
        return "numeric"
    text = s.astype(str)
    avg_len = text.str.len().mean()
    avg_words = text.str.split().str.len().mean()
    n_unique = text.nunique()
    if avg_len > 30 or avg_words >= 4 or (n_unique > 50 and n_unique / len(text) > 0.5):
        return "text"
    return "categorical"


def profile(ws: Workspace, ds_id: int) -> dict:
    """Resumen por columna (tipo deducido, únicos, vacíos) sobre una muestra."""
    ds = get_dataset(ws, ds_id)
    df = load_frame(ws, ds_id, limit=PROFILE_SAMPLE_ROWS)
    cols = []
    for c in ds["columns"]:
        s = df[c]
        kind = infer_kind(s)
        n_unique = int(s.nunique(dropna=True))
        # Objetivo numérico con pocos valores distintos -> probablemente clases.
        if kind == "numeric" and n_unique > 20:
            suggested_task = "regression"
        else:
            suggested_task = "classification"
        cols.append({
            "name": c,
            "kind": kind,
            "n_unique": n_unique,
            "missing": int(s.isna().sum()),
            "examples": [str(v) for v in s.dropna().unique()[:5]],
            "suggested_task": suggested_task,
        })
    return {"dataset_id": ds_id, "sample_rows": len(df), "columns": cols}


def load_frame(ws: Workspace, ds_id: int, columns: list[str] | None = None,
               limit: int | None = None, rowid_index: bool = False) -> pd.DataFrame:
    """Carga columnas de un dataset. Con rowid_index, el índice es el id de fila
    (estable: sirve para el examen fijo por dataset)."""
    ds = get_dataset(ws, ds_id)
    columns = columns or ds["columns"]
    unknown = [c for c in columns if c not in ds["columns"]]
    if unknown:
        raise CoreError("unknown_column", f"Unknown column(s): {', '.join(unknown)}",
                        columns=unknown)
    select = ", ".join(q(c) for c in columns)
    if rowid_index:
        select = "rowid AS __rowid__, " + select
    sql = f"SELECT {select} FROM {q(ds['table_name'])} ORDER BY rowid"
    if limit:
        sql += f" LIMIT {int(limit)}"
    with ws.db() as con:
        df = pd.read_sql_query(sql, con)
    if rowid_index:
        df = df.set_index("__rowid__")
        df.index.name = None
    return df

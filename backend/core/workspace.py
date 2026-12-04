"""Espacio de trabajo: dónde viven la base de datos SQLite y los modelos.

Todo el estado de la aplicación cuelga de una carpeta. La API usa
`data/` en la raíz del proyecto; las pruebas usan una carpeta temporal.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    table_name  TEXT NOT NULL,
    n_rows      INTEGER NOT NULL DEFAULT 0,
    columns     TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    algorithm    TEXT NOT NULL,
    task         TEXT NOT NULL,
    dataset_id   INTEGER,
    dataset_name TEXT,
    target       TEXT NOT NULL,
    features     TEXT NOT NULL,
    params       TEXT NOT NULL,
    metrics      TEXT NOT NULL,
    file         TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    advanced     TEXT NOT NULL DEFAULT '{}',
    history      TEXT NOT NULL DEFAULT '[]',
    label_names  TEXT NOT NULL DEFAULT '{}',
    insights     TEXT NOT NULL DEFAULT 'null',
    request      TEXT NOT NULL DEFAULT 'null',
    threshold    TEXT NOT NULL DEFAULT 'null'
);
CREATE TABLE IF NOT EXISTS evaluations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id     INTEGER NOT NULL,
    dataset_id   INTEGER,
    dataset_name TEXT,
    metrics      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS groups (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    goal        TEXT NOT NULL DEFAULT '',
    metric      TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS group_models (
    group_id    INTEGER NOT NULL,
    model_id    INTEGER NOT NULL,
    added_at    TEXT NOT NULL,
    PRIMARY KEY (group_id, model_id)
);
CREATE TABLE IF NOT EXISTS presets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    config      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""

# Columnas añadidas después de la primera versión: se crean en bases de datos
# antiguas para no perder los modelos ya entrenados.
MIGRATIONS = {
    "models": {
        "advanced": "TEXT NOT NULL DEFAULT '{}'",
        "history": "TEXT NOT NULL DEFAULT '[]'",
        "label_names": "TEXT NOT NULL DEFAULT '{}'",
        "insights": "TEXT NOT NULL DEFAULT 'null'",
        "request": "TEXT NOT NULL DEFAULT 'null'",
        "threshold": "TEXT NOT NULL DEFAULT 'null'",
    },
}


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.models_dir = self.root / "models"
        self.db_path = self.root / "centro.db"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        with self.db() as con:
            con.executescript(SCHEMA)
            for table, cols in MIGRATIONS.items():
                have = {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}
                for col, decl in cols.items():
                    if col not in have:
                        con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

    @contextmanager
    def db(self):
        """Conexión SQLite que confirma al salir y siempre se cierra."""
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

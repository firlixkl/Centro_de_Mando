"""Presets: configuraciones de entrenamiento guardadas con un nombre.

Guardan algoritmo, tarea, parámetros, opciones avanzadas y % de evaluación,
pero no el dataset ni las columnas, para poder reutilizarlas con otros datos.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from .errors import CoreError
from .workspace import Workspace

ALLOWED_KEYS = {"algorithm", "task", "params", "advanced", "test_size"}


def list_presets(ws: Workspace) -> list[dict]:
    with ws.db() as con:
        rows = con.execute("SELECT * FROM presets ORDER BY name").fetchall()
    return [{**dict(r), "config": json.loads(r["config"])} for r in rows]


def save_preset(ws: Workspace, name: str, config: dict) -> dict:
    """Crea el preset o, si ya existe ese nombre, lo sobrescribe."""
    name = name.strip()
    if not name:
        raise CoreError("invalid_name", "The preset needs a name")
    config = {k: v for k, v in config.items() if k in ALLOWED_KEYS}
    if "algorithm" not in config:
        raise CoreError("invalid_preset", "The preset needs an algorithm")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with ws.db() as con:
        try:
            con.execute("INSERT INTO presets(name, config, created_at) VALUES (?, ?, ?)",
                        (name, json.dumps(config), now))
        except sqlite3.IntegrityError:
            con.execute("UPDATE presets SET config=?, created_at=? WHERE name=?",
                        (json.dumps(config), now, name))
    return next(p for p in list_presets(ws) if p["name"] == name)


def delete_preset(ws: Workspace, preset_id: int) -> None:
    with ws.db() as con:
        if con.execute("DELETE FROM presets WHERE id=?", (preset_id,)).rowcount == 0:
            raise CoreError("preset_not_found", f"Preset {preset_id} not found", status=404)

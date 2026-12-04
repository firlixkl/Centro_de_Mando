"""Grupos de modelos: juntar modelos con un mismo objetivo (p. ej. «detector v1»),
meter y sacar modelos y ver su histórico. Todo dentro de la app, sin MLflow."""

from __future__ import annotations

from datetime import datetime, timezone

from . import evaluation, training
from .errors import CoreError
from .workspace import Workspace

ALL_METRICS = evaluation.CLASSIFICATION_METRICS + evaluation.REGRESSION_METRICS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record(ws: Workspace, row) -> dict:
    d = dict(row)
    with ws.db() as con:
        ids = [r["model_id"] for r in con.execute(
            "SELECT model_id FROM group_models WHERE group_id=? ORDER BY added_at", (d["id"],))]
    d["model_ids"] = ids
    return d


def list_groups(ws: Workspace) -> list[dict]:
    with ws.db() as con:
        rows = con.execute("SELECT * FROM groups ORDER BY id DESC").fetchall()
    return [_record(ws, r) for r in rows]


def get_group(ws: Workspace, group_id: int) -> dict:
    with ws.db() as con:
        row = con.execute("SELECT * FROM groups WHERE id=?", (group_id,)).fetchone()
    if row is None:
        raise CoreError("group_not_found", f"Group {group_id} not found", status=404)
    return _record(ws, row)


def _check(name: str, metric: str | None) -> None:
    if not name.strip():
        raise CoreError("invalid_name", "The group needs a name")
    if metric and metric not in ALL_METRICS:
        raise CoreError("invalid_metric", f"Invalid metric: {metric}")


def create_group(ws: Workspace, name: str, goal: str = "", metric: str | None = None) -> dict:
    _check(name, metric)
    with ws.db() as con:
        cur = con.execute("INSERT INTO groups(name, goal, metric, created_at) VALUES (?, ?, ?, ?)",
                          (name.strip(), goal.strip(), metric, _now()))
    return get_group(ws, cur.lastrowid)


def update_group(ws: Workspace, group_id: int, name: str, goal: str = "",
                 metric: str | None = None) -> dict:
    get_group(ws, group_id)
    _check(name, metric)
    with ws.db() as con:
        con.execute("UPDATE groups SET name=?, goal=?, metric=? WHERE id=?",
                    (name.strip(), goal.strip(), metric, group_id))
    return get_group(ws, group_id)


def delete_group(ws: Workspace, group_id: int) -> None:
    """Borra el grupo, no los modelos."""
    get_group(ws, group_id)
    with ws.db() as con:
        con.execute("DELETE FROM group_models WHERE group_id=?", (group_id,))
        con.execute("DELETE FROM groups WHERE id=?", (group_id,))


def add_models(ws: Workspace, group_id: int, model_ids: list[int]) -> dict:
    get_group(ws, group_id)
    for mid in model_ids:
        training.get_model(ws, mid)
    with ws.db() as con:
        con.executemany(
            "INSERT OR IGNORE INTO group_models(group_id, model_id, added_at) VALUES (?, ?, ?)",
            [(group_id, mid, _now()) for mid in model_ids])
    return get_group(ws, group_id)


def remove_model(ws: Workspace, group_id: int, model_id: int) -> dict:
    get_group(ws, group_id)
    with ws.db() as con:
        con.execute("DELETE FROM group_models WHERE group_id=? AND model_id=?", (group_id, model_id))
    return get_group(ws, group_id)

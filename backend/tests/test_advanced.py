"""Modo avanzado: curvas, nombres de clases, presets, migración y trabajos."""

import sqlite3
import time

from fastapi.testclient import TestClient

from api.main import create_app
from core import Workspace, presets, training
from core.training import TrainRequest

FEATURES = {"edad": "numeric", "ciudad": "categorical", "comentario": "text"}


def test_sgd_mode_records_one_point_per_epoch(ws, dataset):
    adv = {"model": {"mode": "sgd", "epochs": 5, "batch_size": 16},
           "general": {"ngram_max": 1}}
    m = training.train(ws, TrainRequest(dataset["id"], "compra", FEATURES, "classification",
                                        "logistic_regression", advanced=adv))
    h = m["history"]
    assert h["x_axis"] == "epochs" and [p["x"] for p in h["points"]] == [1, 2, 3, 4, 5]
    assert "val_loss" in h["points"][0]


def test_sgd_regression(ws, dataset):
    m = training.train(ws, TrainRequest(dataset["id"], "gasto", {"edad": "numeric"},
                                        "regression", "linear_regression",
                                        advanced={"model": {"mode": "sgd", "epochs": 30,
                                                            "batch_size": 8}}))
    assert m["history"]["x_axis"] == "epochs" and m["metrics"]["r2"] > 0.9
    [res] = training.predict(ws, m["id"], [{"edad": 40}])
    assert 90 < res["prediction"] < 110


def test_forest_and_data_size_curves(ws, dataset):
    rf = training.train(ws, TrainRequest(dataset["id"], "gasto", {"edad": "numeric"},
                                         "regression", "random_forest",
                                         params={"n_estimators": 30}))
    assert [p["x"] for p in rf["history"]["points"]] == [10, 20, 30]
    tree = training.train(ws, TrainRequest(dataset["id"], "gasto", {"edad": "numeric"},
                                           "regression", "decision_tree",
                                           advanced={"general": {"curve_points": 4}}))
    assert tree["history"]["x_axis"] == "rows" and len(tree["history"]["points"]) == 4


def test_class_names_show_in_predictions(ws, dataset):
    m = training.train(ws, TrainRequest(dataset["id"], "compra", FEATURES, "classification",
                                        "decision_tree"))
    training.set_label_names(ws, m["id"], {"si": "compra", "no": "no compra"})
    [res] = training.predict(ws, m["id"], [{"edad": 70}])
    assert res["label"] == ("compra" if res["prediction"] == "si" else "no compra")


def test_presets_overwrite_by_name(ws):
    presets.save_preset(ws, "rápido", {"algorithm": "random_forest", "params": {"n_estimators": 10}})
    presets.save_preset(ws, "rápido", {"algorithm": "random_forest", "params": {"n_estimators": 20}})
    [p] = presets.list_presets(ws)
    assert p["config"]["params"]["n_estimators"] == 20


def test_old_database_is_migrated(tmp_path):
    root = tmp_path / "old"
    root.mkdir()
    con = sqlite3.connect(root / "centro.db")
    con.execute("CREATE TABLE models (id INTEGER PRIMARY KEY, name TEXT, algorithm TEXT,"
                " task TEXT, dataset_id INTEGER, dataset_name TEXT, target TEXT,"
                " features TEXT, params TEXT, metrics TEXT, file TEXT, created_at TEXT)")
    con.close()
    Workspace(root)
    cols = {r[1] for r in sqlite3.connect(root / "centro.db").execute("PRAGMA table_info(models)")}
    assert {"history", "label_names", "advanced"} <= cols


def test_background_job_via_api(tmp_path, csv_file):
    client = TestClient(create_app(tmp_path / "data"))
    with open(csv_file, "rb") as fh:
        ds = client.post("/api/datasets", files={"file": ("c.csv", fh)}).json()
    job = client.post("/api/jobs", json={
        "dataset_id": ds["id"], "target": "compra", "task": "classification",
        "algorithm": "random_forest", "features": {"edad": "numeric"},
        "params": {"n_estimators": 20},
    }).json()
    for _ in range(100):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["state"] == "done", job
    assert len(job["points"]) == 2 and job["model_id"]


def test_insights_explain_the_model(ws, dataset):
    """El análisis se guarda con el modelo y cubre datos, columnas y motivos."""
    m = training.train(ws, TrainRequest(dataset["id"], "compra",
                                        {"edad": "numeric", "comentario": "text"},
                                        "classification", "logistic_regression"))
    ins = m["insights"]
    assert "error" not in ins
    assert ins["data"]["rows_used"] == 120 and ins["baseline"]["score"] > 0.4
    assert {c["column"] for c in ins["columns"]} == {"edad", "comentario"}
    assert ins["drivers"]["kind"] == "linear" and ins["findings"]

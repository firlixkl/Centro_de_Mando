"""Prueba de humo de la API: subir CSV, entrenar y predecir por HTTP."""

from fastapi.testclient import TestClient

from api.main import create_app


def test_upload_train_predict(tmp_path, csv_file):
    client = TestClient(create_app(tmp_path / "data"))
    with open(csv_file, "rb") as fh:
        ds = client.post("/api/datasets", files={"file": ("c.csv", fh)}).json()
    assert ds["n_rows"] == 120

    r = client.post("/api/models/train", json={
        "dataset_id": ds["id"], "target": "compra", "task": "classification",
        "algorithm": "random_forest", "features": {"edad": "numeric"},
        "params": {"n_estimators": 20},
    })
    assert r.status_code == 200, r.text
    pred = client.post(f"/api/models/{r.json()['id']}/predict", json={"rows": [{"edad": 20}]})
    assert pred.json()["results"][0]["prediction"] == "no"

    err = client.get("/api/models/999")
    assert err.status_code == 404 and err.json()["code"] == "model_not_found"


def test_beta_endpoints(tmp_path, csv_file):
    """Grupos, examen fijo + validación cruzada, umbral, evaluar y reentrenar por HTTP."""
    client = TestClient(create_app(tmp_path / "data"))
    with open(csv_file, "rb") as fh:
        ds = client.post("/api/datasets", files={"file": ("c.csv", fh)}).json()
    g = client.post("/api/groups", json={"name": "detector v1", "goal": "x", "metric": None})
    assert g.status_code == 200, g.text
    r = client.post("/api/models/train", json={
        "dataset_id": ds["id"], "target": "compra", "task": "classification",
        "algorithm": "logistic_regression", "features": {"edad": "numeric", "gasto": "numeric"},
        "metric": "accuracy", "cv_folds": 3, "fixed_test": True, "group_id": g.json()["id"],
    })
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["metrics"]["primary"] == "accuracy" and m["metrics"]["split"] == "fixed"
    assert m["metrics"]["cv"]["folds"] == 3
    assert client.get("/api/groups").json()[0]["model_ids"] == [m["id"]]

    info = client.get(f"/api/models/{m['id']}/threshold").json()
    assert len(info["points"]) == 101
    put = client.put(f"/api/models/{m['id']}/threshold", json={"positive": info["positive"], "threshold": 0.3})
    assert put.status_code == 200 and put.json()["threshold"]["threshold"] == 0.3

    ev = client.post(f"/api/models/{m['id']}/evaluations", json={"dataset_id": ds["id"]})
    assert ev.status_code == 200 and ev.json()["metrics"]["rows"] == 120
    assert len(client.get(f"/api/models/{m['id']}/evaluations").json()) == 1

    job = client.post(f"/api/models/{m['id']}/retrain")
    assert job.status_code == 200, job.text
    added = client.post(f"/api/groups/{g.json()['id']}/models", json={"model_ids": [m["id"]]})
    assert added.status_code == 200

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

"""Beta: métrica principal, examen fijo, validación cruzada, umbral, grupos,
evaluar con otro dataset y reentrenar."""

import pytest

from core import CoreError, datasets, groups, training
from core.training import TrainRequest

F = {"edad": "numeric", "ciudad": "categorical"}


def req(ds, algo="decision_tree", **kw):
    return TrainRequest(ds["id"], "compra", F, "classification", algo, **kw)


def test_fixed_test_rows_are_the_same_for_every_model(ws, dataset):
    a = training.train(ws, req(dataset, advanced={"general": {"random_state": 1}}))
    b = training.train(ws, req(dataset, "logistic_regression",
                               advanced={"general": {"random_state": 99}}))
    assert a["metrics"]["split"] == b["metrics"]["split"] == "fixed"
    assert a["metrics"]["test_rows"] == b["metrics"]["test_rows"]
    assert a["metrics"]["primary"] == "f1_macro"


def test_cross_validation_and_metric_choice(ws, dataset):
    m = training.train(ws, req(dataset, metric="accuracy", cv_folds=3))
    cv = m["metrics"]["cv"]
    assert cv["folds"] == 3 and len(cv["metrics"]["accuracy"]["values"]) == 3
    assert m["metrics"]["primary"] == "accuracy"
    with pytest.raises(CoreError):
        training.train(ws, req(dataset, metric="r2"))


def test_threshold_changes_predictions(ws, dataset):
    m = training.train(ws, req(dataset, "logistic_regression"))
    info = training.threshold_info(ws, m["id"], "si")
    assert len(info["points"]) == 101 and info["points"][0]["fn"] == 0  # umbral 0: todo «si»
    training.set_threshold(ws, m["id"], "si", 0.0)
    [res] = training.predict(ws, m["id"], [{"edad": 18, "ciudad": "Madrid"}])
    assert res["prediction"] == "si"


def test_evaluate_on_other_dataset_and_retrain(ws, dataset, csv_file):
    m = training.train(ws, req(dataset))
    other = datasets.import_csv(ws, csv_file, "otro")
    ev = training.evaluate_on_dataset(ws, m["id"], other["id"])
    assert ev["metrics"]["rows"] == 120 and training.list_evaluations(ws, m["id"])
    again = training.train(ws, training.retrain_request(ws, m["id"]))
    assert again["metrics"]["f1_macro"] == m["metrics"]["f1_macro"]


def test_groups_and_auto_add(ws, dataset):
    g = groups.create_group(ws, "detector v1", "encontrar compradores")
    m = training.train(ws, req(dataset, group_id=g["id"]))
    assert groups.get_group(ws, g["id"])["model_ids"] == [m["id"]]
    groups.remove_model(ws, g["id"], m["id"])
    assert groups.get_group(ws, g["id"])["model_ids"] == []

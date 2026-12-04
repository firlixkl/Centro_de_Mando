import pytest

from core import CoreError, models, training
from core.training import TrainRequest

FEATURES = {"edad": "numeric", "ciudad": "categorical", "comentario": "text"}


@pytest.mark.parametrize("algorithm", ["logistic_regression", "decision_tree", "random_forest"])
def test_classification_train_predict_delete(ws, dataset, algorithm):
    m = training.train(ws, TrainRequest(dataset["id"], "compra", FEATURES,
                                        "classification", algorithm))
    assert m["metrics"]["accuracy"] > 0.8

    [res] = training.predict(ws, m["id"], [{"edad": 65, "ciudad": "Madrid",
                                           "comentario": "me encanta el producto"}])
    assert res["prediction"] == "si"
    assert set(res["probabilities"]) == {"si", "no"}

    training.delete_model(ws, m["id"])
    assert training.list_models(ws) == []


@pytest.mark.parametrize("algorithm", ["linear_regression", "decision_tree", "random_forest"])
def test_regression(ws, dataset, algorithm):
    m = training.train(ws, TrainRequest(dataset["id"], "gasto", {"edad": "numeric"},
                                        "regression", algorithm))
    assert m["metrics"]["r2"] > 0.9


def test_rejects_wrong_task_and_bad_params(ws, dataset):
    with pytest.raises(CoreError) as e:
        training.train(ws, TrainRequest(dataset["id"], "gasto", FEATURES,
                                        "regression", "logistic_regression"))
    assert e.value.code == "task_not_supported"
    with pytest.raises(CoreError) as e:
        training.train(ws, TrainRequest(dataset["id"], "compra", FEATURES, "classification",
                                        "random_forest", params={"n_estimators": 0}))
    assert e.value.code == "invalid_param"


def test_every_registered_model_describes_itself():
    for spec in models.available():
        d = spec.to_dict()
        assert d["tasks"] and d["label"]["es"] and d["label"]["en"]
        spec.resolve_params({})  # los valores por defecto son válidos

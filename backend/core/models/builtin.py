"""Los cuatro algoritmos del MVP. Copia uno de estos como plantilla."""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .registry import ModelSpec, Param, register

MAX_DEPTH = Param(
    "max_depth", "int", None, nullable=True, min=1, max=200,
    label={"es": "Profundidad máxima", "en": "Max depth"},
    help={"es": "Vacío = sin límite. Valores bajos evitan sobreajuste.",
          "en": "Empty = unlimited. Low values reduce overfitting."},
)
MIN_SAMPLES_LEAF = Param(
    "min_samples_leaf", "int", 1, min=1, max=10_000,
    label={"es": "Mínimo de muestras por hoja", "en": "Min samples per leaf"},
)


@register
class LogisticRegressionSpec(ModelSpec):
    key = "logistic_regression"
    label = {"es": "Regresión logística", "en": "Logistic regression"}
    description = {
        "es": "Clasificador lineal rápido e interpretable. Buen punto de partida.",
        "en": "Fast, interpretable linear classifier. A good baseline.",
    }
    tasks = ("classification",)
    params = [
        Param("C", "float", 1.0, min=1e-4, max=1e4,
              label={"es": "C (inverso de la regularización)", "en": "C (inverse regularization)"},
              help={"es": "Más bajo = modelo más simple.", "en": "Lower = simpler model."}),
        Param("max_iter", "int", 1000, min=10, max=100_000,
              label={"es": "Iteraciones máximas", "en": "Max iterations"}),
        Param("class_weight", "choice", "none", choices=["none", "balanced"],
              label={"es": "Peso de clases", "en": "Class weight"},
              help={"es": "'balanced' ayuda si hay clases minoritarias.",
                    "en": "'balanced' helps with minority classes."}),
    ]

    def build(self, task, p):
        return LogisticRegression(
            C=p["C"], max_iter=p["max_iter"],
            class_weight=None if p["class_weight"] == "none" else p["class_weight"],
        )


@register
class LinearRegressionSpec(ModelSpec):
    key = "linear_regression"
    label = {"es": "Regresión lineal", "en": "Linear regression"}
    description = {
        "es": "Predice un número como combinación lineal de las variables.",
        "en": "Predicts a number as a linear combination of the inputs.",
    }
    tasks = ("regression",)
    params = [
        Param("fit_intercept", "bool", True,
              label={"es": "Ajustar intercepto", "en": "Fit intercept"}),
    ]

    def build(self, task, p):
        return LinearRegression(fit_intercept=p["fit_intercept"])


@register
class DecisionTreeSpec(ModelSpec):
    key = "decision_tree"
    label = {"es": "Árbol de decisión", "en": "Decision tree"}
    description = {
        "es": "Reglas si/entonces. Fácil de entender; tiende a sobreajustar.",
        "en": "If/then rules. Easy to understand; tends to overfit.",
    }
    tasks = ("classification", "regression")
    params = [MAX_DEPTH, MIN_SAMPLES_LEAF]

    def build(self, task, p):
        cls = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
        return cls(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                   random_state=42)


@register
class RandomForestSpec(ModelSpec):
    key = "random_forest"
    label = {"es": "Random forest", "en": "Random forest"}
    description = {
        "es": "Muchos árboles que votan. Robusto y preciso sin mucho ajuste.",
        "en": "Many voting trees. Robust and accurate with little tuning.",
    }
    tasks = ("classification", "regression")
    params = [
        Param("n_estimators", "int", 100, min=1, max=5000,
              label={"es": "Número de árboles", "en": "Number of trees"}),
        MAX_DEPTH,
        MIN_SAMPLES_LEAF,
    ]

    def build(self, task, p):
        cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        return cls(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                   min_samples_leaf=p["min_samples_leaf"], n_jobs=-1, random_state=42)

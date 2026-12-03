"""Los cuatro algoritmos del MVP. Copia uno de estos como plantilla.

Cada modelo tiene:
- params:          lo básico, siempre visible.
- advanced_params: lo interno del entrenamiento, solo en modo avanzado.
- build():         crea el estimador de scikit-learn.
- fit():           (opcional) cómo entrenarlo paso a paso para la curva.
"""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import (
    LinearRegression, LogisticRegression, SGDClassifier, SGDRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..curves import forest_curve, sgd_curve
from .registry import ModelSpec, Param, register

# --------------------------------------------------------------------------- #
# Parámetros compartidos
# --------------------------------------------------------------------------- #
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
MAX_FEATURES = Param(
    "max_features", "choice", "default", choices=["default", "sqrt", "log2", "all"],
    label={"es": "Variables probadas por corte", "en": "Features tried per split"},
    help={"es": "Menos variables = árboles más distintos entre sí.",
          "en": "Fewer features = more diverse trees."},
)


def _max_features(value):
    return {"default": None, "all": 1.0}.get(value, value)


def sgd_params(default_schedule: str) -> list[Param]:
    """Parámetros del modo 'por lotes' (descenso de gradiente estocástico)."""
    return [
        Param("mode", "choice", "classic", choices=["classic", "sgd"],
              label={"es": "Modo de entrenamiento", "en": "Training mode"},
              help={"es": "classic: solución exacta de una vez. sgd: por lotes y "
                          "épocas (aquí aplican lote, épocas y tasa).",
                    "en": "classic: exact one-shot solution. sgd: mini-batches and "
                          "epochs (batch, epochs and rate apply)."}),
        Param("epochs", "int", 20, min=1, max=1000,
              label={"es": "Épocas (sgd)", "en": "Epochs (sgd)"},
              help={"es": "Pasadas completas por los datos.", "en": "Full passes over the data."}),
        Param("batch_size", "int", 256, min=1, max=1_000_000,
              label={"es": "Tamaño de lote (sgd)", "en": "Batch size (sgd)"},
              help={"es": "Filas que ve el modelo en cada actualización.",
                    "en": "Rows seen per update."}),
        Param("learning_rate", "choice", default_schedule,
              choices=["optimal", "constant", "invscaling"],
              label={"es": "Tasa de aprendizaje (sgd)", "en": "Learning-rate schedule (sgd)"}),
        Param("eta0", "float", 0.01, min=1e-6, max=10,
              label={"es": "Tasa inicial η0 (sgd)", "en": "Initial rate η0 (sgd)"},
              help={"es": "No se usa con 'optimal'.", "en": "Unused with 'optimal'."}),
        Param("patience", "int", 0, min=0, max=1000,
              label={"es": "Parada temprana: paciencia (sgd)", "en": "Early stopping patience (sgd)"},
              help={"es": "Épocas sin mejorar antes de parar. 0 = desactivada.",
                    "en": "Epochs without improvement before stopping. 0 = off."}),
    ]


# --------------------------------------------------------------------------- #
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
    advanced_params = [
        Param("solver", "choice", "lbfgs", choices=["lbfgs", "liblinear", "saga"],
              label={"es": "Algoritmo de optimización (classic)", "en": "Solver (classic)"}),
        *sgd_params("optimal"),
    ]

    def build(self, task, p, adv):
        return LogisticRegression(
            C=p["C"], max_iter=p["max_iter"], solver=adv.get("solver", "lbfgs"),
            class_weight=None if p["class_weight"] == "none" else p["class_weight"],
        )

    def fit(self, ctx, p, adv):
        if adv["mode"] != "sgd":
            return super().fit(ctx, p, adv)
        model = SGDClassifier(
            loss="log_loss", alpha=1.0 / (p["C"] * len(ctx.y_train)),  # equivale a C
            learning_rate=adv["learning_rate"], eta0=adv["eta0"],
            random_state=ctx.random_state,
        )
        return sgd_curve(model, ctx, adv["epochs"], adv["batch_size"], adv["patience"],
                         balanced=p["class_weight"] == "balanced")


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
    advanced_params = [
        *sgd_params("invscaling"),
        Param("alpha", "float", 0.0001, min=0, max=100,
              label={"es": "Regularización L2 α (sgd)", "en": "L2 regularization α (sgd)"}),
    ]

    def build(self, task, p, adv):
        return LinearRegression(fit_intercept=p["fit_intercept"])

    def fit(self, ctx, p, adv):
        if adv["mode"] != "sgd":
            return super().fit(ctx, p, adv)
        model = SGDRegressor(
            alpha=adv["alpha"], fit_intercept=p["fit_intercept"],
            learning_rate=adv["learning_rate"], eta0=adv["eta0"],
            random_state=ctx.random_state,
        )
        return sgd_curve(model, ctx, adv["epochs"], adv["batch_size"], adv["patience"])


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
    advanced_params = [
        Param("splitter", "choice", "best", choices=["best", "random"],
              label={"es": "Elección del corte", "en": "Split strategy"}),
        Param("min_samples_split", "int", 2, min=2, max=10_000,
              label={"es": "Mínimo de muestras para dividir", "en": "Min samples to split"}),
        MAX_FEATURES,
    ]

    def build(self, task, p, adv):
        cls = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
        return cls(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                   splitter=adv.get("splitter", "best"),
                   min_samples_split=adv.get("min_samples_split", 2),
                   max_features=_max_features(adv.get("max_features", "default")),
                   random_state=adv.get("random_state", 42))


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
    advanced_params = [
        Param("trees_per_step", "int", 10, min=1, max=1000,
              label={"es": "Árboles por paso de la curva", "en": "Trees per curve step"},
              help={"es": "Cada cuántos árboles se mide el progreso.",
                    "en": "How often progress is measured."}),
        Param("max_samples", "float", None, nullable=True, min=0.01, max=1.0,
              label={"es": "Fracción de filas por árbol", "en": "Row fraction per tree"},
              help={"es": "Vacío = todas (con reemplazo). Menos = más rápido y diverso.",
                    "en": "Empty = all (with replacement). Lower = faster, more diverse."}),
        MAX_FEATURES,
        Param("n_jobs", "int", -1, min=-1, max=256,
              label={"es": "Núcleos de CPU", "en": "CPU cores"},
              help={"es": "-1 = todos.", "en": "-1 = all."}),
    ]

    def build(self, task, p, adv):
        cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        return cls(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                   min_samples_leaf=p["min_samples_leaf"],
                   max_samples=adv.get("max_samples"),
                   max_features=_max_features(adv.get("max_features", "default"))
                   or ("sqrt" if task == "classification" else 1.0),
                   n_jobs=adv.get("n_jobs", -1) or None, random_state=adv.get("random_state", 42))

    def fit(self, ctx, p, adv):
        return forest_curve(self.build(ctx.task, p, adv), ctx,
                            total=p["n_estimators"], step=adv["trees_per_step"])

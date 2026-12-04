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
    "max_features", "choice", "default", group="tree", choices=["default", "sqrt", "log2", "all"],
    choice_labels={"default": {"es": "Por defecto", "en": "Default"},
                   "sqrt": {"es": "Raíz cuadrada del total", "en": "Square root of total"},
                   "log2": {"es": "Logaritmo en base 2 del total", "en": "Log2 of total"},
                   "all": {"es": "Todas", "en": "All"}},
    label={"es": "Variables probadas por corte", "en": "Features tried per split"},
    help={"es": "Menos variables = árboles más distintos entre sí.",
          "en": "Fewer features = more diverse trees."},
)


def _max_features(value):
    return {"default": None, "all": 1.0}.get(value, value)


def sgd_params(default_schedule: str) -> list[Param]:
    """Parámetros del modo 'por lotes' (descenso de gradiente estocástico)."""
    return [
        Param("mode", "choice", "classic", choices=["classic", "sgd"], group="mode",
              choice_labels={"classic": {"es": "Clásico (de una vez)", "en": "Classic (one shot)"},
                             "sgd": {"es": "Por lotes y épocas (SGD)", "en": "Mini-batches and epochs (SGD)"}},
              label={"es": "Modo de entrenamiento", "en": "Training mode"},
              help={"es": "classic: solución exacta de una vez. sgd: por lotes y "
                          "épocas (aquí aplican lote, épocas y tasa).",
                    "en": "classic: exact one-shot solution. sgd: mini-batches and "
                          "epochs (batch, epochs and rate apply)."}),
        Param("epochs", "int", 20, group="sgd", show_if={"mode": "sgd"}, min=1, max=1000,
              label={"es": "Épocas", "en": "Epochs"},
              help={"es": "Pasadas completas por los datos.", "en": "Full passes over the data."}),
        Param("batch_size", "int", 256, group="sgd", show_if={"mode": "sgd"}, min=1, max=1_000_000,
              label={"es": "Tamaño de lote", "en": "Batch size"},
              help={"es": "Filas que ve el modelo en cada actualización.",
                    "en": "Rows seen per update."}),
        Param("learning_rate", "choice", default_schedule, group="sgd", show_if={"mode": "sgd"},
              choices=["optimal", "constant", "invscaling"],
              choice_labels={"optimal": {"es": "Óptima (automática)", "en": "Optimal (automatic)"},
                             "constant": {"es": "Constante (η0)", "en": "Constant (η0)"},
                             "invscaling": {"es": "Decreciente desde η0", "en": "Decreasing from η0"}},
              label={"es": "Tasa de aprendizaje", "en": "Learning-rate schedule"}),
        Param("eta0", "float", 0.01, group="sgd", show_if={"mode": "sgd"}, min=1e-6, max=10,
              label={"es": "Tasa inicial η0", "en": "Initial rate η0"},
              help={"es": "No se usa con 'optimal'.", "en": "Unused with 'optimal'."}),
        Param("patience", "int", 0, group="sgd", show_if={"mode": "sgd"}, min=0, max=1000,
              label={"es": "Parada temprana: paciencia", "en": "Early stopping patience"},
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
              choice_labels={"none": {"es": "Igual para todas", "en": "Equal"},
                             "balanced": {"es": "Equilibrado", "en": "Balanced"}},
              label={"es": "Peso de clases", "en": "Class weight"},
              help={"es": "'balanced' ayuda si hay clases minoritarias.",
                    "en": "'balanced' helps with minority classes."}),
    ]
    advanced_params = [
        Param("solver", "choice", "lbfgs", group="classic", show_if={"mode": "classic"}, choices=["lbfgs", "liblinear", "saga"],
              label={"es": "Algoritmo de optimización", "en": "Solver"}),
        *sgd_params("optimal"),
    ]

    def build(self, task, p, adv):
        return LogisticRegression(
            C=p["C"], max_iter=p["max_iter"], solver=adv.get("solver", "lbfgs"),
            class_weight=None if p["class_weight"] == "none" else p["class_weight"],
        )

    def cv_estimator(self, task, p, adv):
        if adv["mode"] != "sgd":
            return self.build(task, p, adv)
        # Equivalente de una vez: las mismas épocas, sin curva.
        return SGDClassifier(loss="log_loss", alpha=1.0 / (p["C"] * adv.get("n_rows", 1000)), max_iter=adv["epochs"],
                             tol=None, learning_rate=adv["learning_rate"], eta0=adv["eta0"],
                             class_weight=None if p["class_weight"] == "none" else p["class_weight"],
                             random_state=adv.get("random_state", 42))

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
        Param("alpha", "float", 0.0001, group="sgd", show_if={"mode": "sgd"}, min=0, max=100,
              label={"es": "Regularización L2 α", "en": "L2 regularization α"}),
    ]

    def build(self, task, p, adv):
        return LinearRegression(fit_intercept=p["fit_intercept"])

    def cv_estimator(self, task, p, adv):
        if adv["mode"] != "sgd":
            return self.build(task, p, adv)
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.preprocessing import StandardScaler
        return TransformedTargetRegressor(
            regressor=SGDRegressor(alpha=adv["alpha"], fit_intercept=p["fit_intercept"],
                                   max_iter=adv["epochs"], tol=None,
                                   learning_rate=adv["learning_rate"], eta0=adv["eta0"],
                                   random_state=adv.get("random_state", 42)),
            transformer=StandardScaler())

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
        Param("splitter", "choice", "best", group="tree",
              choice_labels={"best": {"es": "El mejor corte", "en": "Best split"},
                             "random": {"es": "Corte aleatorio", "en": "Random split"}}, choices=["best", "random"],
              label={"es": "Elección del corte", "en": "Split strategy"}),
        Param("min_samples_split", "int", 2, group="tree", min=2, max=10_000,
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
        Param("trees_per_step", "int", 10, group="curve", min=1, max=1000,
              label={"es": "Árboles por paso de la curva", "en": "Trees per curve step"},
              help={"es": "Cada cuántos árboles se mide el progreso.",
                    "en": "How often progress is measured."}),
        Param("max_samples", "float", None, group="tree", nullable=True, min=0.01, max=1.0,
              label={"es": "Fracción de filas por árbol", "en": "Row fraction per tree"},
              help={"es": "Vacío = todas (con reemplazo). Menos = más rápido y diverso.",
                    "en": "Empty = all (with replacement). Lower = faster, more diverse."}),
        MAX_FEATURES,
        Param("n_jobs", "int", -1, group="performance", min=-1, max=256,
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

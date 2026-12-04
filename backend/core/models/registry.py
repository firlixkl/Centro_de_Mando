from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from ..errors import CoreError

Task = Literal["classification", "regression"]


@dataclass
class Param:
    """Un hiperparámetro editable desde la interfaz."""

    name: str
    type: Literal["int", "float", "bool", "choice"]
    default: Any
    label: dict[str, str]                  # {"es": ..., "en": ...}
    help: dict[str, str] = field(default_factory=dict)
    min: float | None = None
    max: float | None = None
    choices: list[str] | None = None
    nullable: bool = False                 # vacío = None (p. ej. "sin límite")
    group: str = "main"                    # bloque en el que se muestra en la interfaz
    show_if: dict[str, Any] | None = None  # solo visible si otro parámetro vale esto
    choice_labels: dict[str, dict[str, str]] | None = None  # texto legible de cada opción

    def coerce(self, raw: Any) -> Any:
        if raw is None or raw == "":
            if self.nullable:
                return None
            return self.default
        try:
            if self.type == "int":
                value: Any = int(raw)
            elif self.type == "float":
                value = float(raw)
            elif self.type == "bool":
                value = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "yes")
            else:
                value = str(raw)
        except (TypeError, ValueError) as exc:
            raise CoreError("invalid_param", f"Invalid value for {self.name}: {raw!r}",
                            param=self.name) from exc
        if self.type == "choice" and value not in (self.choices or []):
            raise CoreError("invalid_param", f"Invalid value for {self.name}: {raw!r}",
                            param=self.name)
        if self.type in ("int", "float"):
            if (self.min is not None and value < self.min) or (
                self.max is not None and value > self.max
            ):
                raise CoreError("invalid_param",
                                f"{self.name} must be between {self.min} and {self.max}",
                                param=self.name)
        return value


class ModelSpec:
    """Describe un algoritmo: qué tareas resuelve, sus parámetros y cómo construirlo."""

    key: str = ""
    label: dict[str, str] = {}
    description: dict[str, str] = {}
    tasks: tuple[Task, ...] = ()
    params: list[Param] = []
    # Parámetros internos del entrenamiento, visibles solo en el modo avanzado.
    advanced_params: list[Param] = []

    def build(self, task: Task, params: dict[str, Any], advanced: dict[str, Any]):
        """Devuelve un estimador de scikit-learn sin entrenar."""
        raise NotImplementedError

    def fit(self, ctx, params: dict[str, Any], advanced: dict[str, Any]):
        """Entrena informando de la curva de aprendizaje y devuelve el estimador.

        Por defecto: curva por cantidad de datos (vale para cualquier modelo).
        Los modelos con épocas o árboles la sobrescriben (ver builtin.py).
        """
        from ..curves import data_size_curve
        return data_size_curve(self.build(ctx.task, params, advanced), ctx)

    def cv_estimator(self, task: Task, params: dict[str, Any], advanced: dict[str, Any]):
        """Estimador para la validación cruzada (se entrena de una vez, sin curva).
        Por defecto, el mismo que build()."""
        return self.build(task, params, advanced)

    def resolve_params(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        return resolve(self.params, raw)

    def resolve_advanced(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        return resolve(self.advanced_params, raw)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "tasks": list(self.tasks),
            "params": [asdict(p) for p in self.params],
            "advanced_params": [asdict(p) for p in self.advanced_params],
        }


def resolve(spec: list[Param], raw: dict[str, Any] | None) -> dict[str, Any]:
    """Valida y completa con valores por defecto un diccionario de parámetros."""
    raw = raw or {}
    known = {p.name for p in spec}
    extra = [k for k in raw if k not in known]
    if extra:
        raise CoreError("invalid_param", f"Unknown parameter(s): {', '.join(extra)}",
                        param=extra[0])
    return {p.name: p.coerce(raw.get(p.name, p.default)) for p in spec}


REGISTRY: dict[str, ModelSpec] = {}


def register(cls: type[ModelSpec]) -> type[ModelSpec]:
    spec = cls()
    if not spec.key:
        raise ValueError(f"{cls.__name__} needs a key")
    REGISTRY[spec.key] = spec
    return cls


def get(key: str) -> ModelSpec:
    try:
        return REGISTRY[key]
    except KeyError:
        raise CoreError("unknown_algorithm", f"Unknown algorithm: {key}") from None


def available(task: Task | None = None) -> list[ModelSpec]:
    return [s for s in REGISTRY.values() if task is None or task in s.tasks]

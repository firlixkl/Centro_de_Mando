"""Catálogo de algoritmos.

Para añadir un modelo nuevo: crea una subclase de `ModelSpec` en
`builtin.py` (o en un archivo nuevo importado aquí) y decórala con
`@register`. La API y la interfaz lo muestran solas, con su formulario
de parámetros, sin tocar nada más.
"""

from .registry import REGISTRY, ModelSpec, Param, available, get, register
from . import builtin  # noqa: F401  (registra los modelos incluidos)

__all__ = ["REGISTRY", "ModelSpec", "Param", "available", "get", "register"]

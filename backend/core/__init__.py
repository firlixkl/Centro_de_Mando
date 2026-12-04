"""Núcleo del centro de mando: datos, modelos y entrenamiento.

No depende de FastAPI ni del frontend: se puede usar desde scripts,
notebooks o pruebas automáticas.
"""

from .errors import CoreError
from .workspace import Workspace

__all__ = ["CoreError", "Workspace"]

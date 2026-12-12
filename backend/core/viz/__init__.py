"""«Ver por dentro»: abrir el modelo y mirar qué pasa en cada capa.

Ollama no enseña las activaciones, así que aquí se carga el mismo modelo con
PyTorch + transformers (pesos de Hugging Face). Es opcional y pesado (~3 GB):
se instala con `python3 run.py setup-viz`. Si no está instalado, el resto de
Centro de mando funciona igual.
"""

from __future__ import annotations

import os

# Transformers intenta descargar «kernels» (código compilado) del Hub para ir más
# rápido. Aquí no hace falta, y es mejor no ejecutar código descargado: apagado.
os.environ.setdefault("USE_HUB_KERNELS", "NO")


def available() -> tuple[bool, str | None]:
    """¿Están torch y transformers? Devuelve (sí/no, motivo si no)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, str(exc)
    return True, None

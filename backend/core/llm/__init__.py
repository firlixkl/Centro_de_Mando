"""Modelos de lenguaje (LLM): conector con Ollama, configuración por proyecto,
inferencia con métricas y banco de preguntas.

Separado del machine learning clásico: nada de aquí importa scikit-learn.
"""

from .config import LLMConfig, load_config, save_config, update_config
from .ollama import Ollama

__all__ = ["LLMConfig", "Ollama", "load_config", "save_config", "update_config"]

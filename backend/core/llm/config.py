"""Configuración del modelo de lenguaje de un proyecto: `config/llm.json`.

- model: nombre del modelo en Ollama (p. ej. qwen3:1.7b).
- system: prompt de sistema, las instrucciones fijas que definen su papel.
- temperature: cuánto se arriesga al elegir palabras (0 = siempre la más probable).
- num_ctx: tamaño del contexto, cuántos tokens «recuerda» a la vez.
- think: si el modelo razona en voz alta antes de responder (los que lo admiten).
- repeat_penalty: castigo a repetir lo ya escrito (1 = ninguno). Los modelos
  pequeños tienden a repetirse en bucle; 1.1-1.2 suele bastar.
- rag_enabled / rag_top_k / rag_min_score / embed_model: RAG. Si está activo, en
  cada pregunta se buscan los `rag_top_k` fragmentos de `conocimiento/` más
  parecidos (con nota >= rag_min_score) y se añaden al prompt de sistema.
- num_predict: máximo de tokens por respuesta. Sin límite, un modelo pequeño
  puede entrar en bucle y escribir sin parar (y bloquear a Ollama, que atiende
  las peticiones de una en una).
- rag_hybrid: mezclar la búsqueda por significado con la de palabras exactas (BM25).
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from ..errors import CoreError
from ..projects import DEFAULT_LLM_CONFIG


@dataclass
class LLMConfig:
    model: str = DEFAULT_LLM_CONFIG["model"]
    system: str = DEFAULT_LLM_CONFIG["system"]
    temperature: float = DEFAULT_LLM_CONFIG["temperature"]
    num_ctx: int = DEFAULT_LLM_CONFIG["num_ctx"]
    think: bool = DEFAULT_LLM_CONFIG["think"]
    num_predict: int = DEFAULT_LLM_CONFIG["num_predict"]
    repeat_penalty: float = DEFAULT_LLM_CONFIG["repeat_penalty"]
    rag_enabled: bool = DEFAULT_LLM_CONFIG["rag_enabled"]
    rag_top_k: int = DEFAULT_LLM_CONFIG["rag_top_k"]
    rag_min_score: float = DEFAULT_LLM_CONFIG["rag_min_score"]
    embed_model: str = DEFAULT_LLM_CONFIG["embed_model"]
    rag_hybrid: bool = DEFAULT_LLM_CONFIG["rag_hybrid"]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LLMConfig":
        known = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not str(self.model).strip():
            raise CoreError("invalid_param", "The model name is empty", param="model")
        try:
            self.temperature = float(self.temperature)
            self.num_ctx = int(self.num_ctx)
            self.num_predict = int(self.num_predict)
            self.repeat_penalty = float(self.repeat_penalty)
            self.rag_top_k = int(self.rag_top_k)
            self.rag_min_score = float(self.rag_min_score)
        except (TypeError, ValueError) as exc:
            raise CoreError("invalid_param", "Invalid number in the config") from exc
        if not 0 <= self.temperature <= 2:
            raise CoreError("invalid_param", "temperature must be between 0 and 2", param="temperature")
        if not 256 <= self.num_ctx <= 262144:
            raise CoreError("invalid_param", "num_ctx must be between 256 and 262144", param="num_ctx")
        if not 16 <= self.num_predict <= 32768:
            raise CoreError("invalid_param", "num_predict must be between 16 and 32768", param="num_predict")
        if not 1 <= self.repeat_penalty <= 2:
            raise CoreError("invalid_param", "repeat_penalty must be between 1 and 2", param="repeat_penalty")
        if not 1 <= self.rag_top_k <= 12:
            raise CoreError("invalid_param", "rag_top_k must be between 1 and 12", param="rag_top_k")
        if not 0 <= self.rag_min_score <= 1:
            raise CoreError("invalid_param", "rag_min_score must be between 0 and 1", param="rag_min_score")
        if not str(self.embed_model).strip():
            raise CoreError("invalid_param", "The embedding model is empty", param="embed_model")
        self.rag_enabled = bool(self.rag_enabled)
        self.rag_hybrid = bool(self.rag_hybrid)
        self.think = bool(self.think)

    def options(self) -> dict[str, Any]:
        """Parámetros en el formato que espera Ollama."""
        return {"temperature": self.temperature, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "repeat_penalty": self.repeat_penalty}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def config_path(project_dir: Path) -> Path:
    return Path(project_dir) / "config" / "llm.json"


def load_config(project_dir: Path) -> LLMConfig:
    path = config_path(project_dir)
    if not path.is_file():
        raise CoreError("not_llm_project", "This project has no language model", status=400)
    return LLMConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_config(project_dir: Path, raw: dict[str, Any]) -> LLMConfig:
    cfg = LLMConfig.from_dict(raw)
    path = config_path(project_dir)
    if not path.parent.is_dir():
        raise CoreError("not_llm_project", "This project has no language model", status=400)
    path.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg


_WRITE_LOCK = threading.Lock()


def update_config(project_dir: Path, patch: dict[str, Any]) -> LLMConfig:
    """Cambia solo los campos de `patch` y deja el resto como está en disco.

    Así dos pantallas que editan partes distintas (Configuración y Conocimiento)
    no se pisan la una a la otra con copias viejas."""
    known = {f.name for f in fields(LLMConfig)}
    unknown = sorted(set(patch) - known)
    if unknown:
        raise CoreError("invalid_param", f"Unknown setting: {', '.join(unknown)}", param=unknown[0])
    with _WRITE_LOCK:   # leer y escribir de una vez: dos cambios seguidos no se pierden
        return save_config(project_dir, {**load_config(project_dir).to_dict(), **patch})

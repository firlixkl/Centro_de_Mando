"""Cliente mínimo de la API HTTP de Ollama (https://docs.ollama.com/api).

Ollama es el servidor que carga el modelo en la GPU y genera el texto.
Aquí solo se le hacen peticiones; no hace falta su librería de Python.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

from ..errors import CoreError

DEFAULT_URL = "http://127.0.0.1:11434"
KEEP_ALIVE = "30m"  # cuánto tiempo deja Ollama el modelo cargado en la GPU tras usarlo


def default_url() -> str:
    url = os.environ.get("OLLAMA_HOST", DEFAULT_URL)
    return url if url.startswith("http") else f"http://{url}"


class Ollama:
    def __init__(self, base_url: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout: float = 300):
        self.base_url = (base_url or default_url()).rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, transport=transport,
                                    timeout=httpx.Timeout(timeout, connect=3))

    # --------------------------------------------------------------- básico
    def _get(self, path: str) -> dict:
        try:
            res = self._client.get(path)
        except httpx.HTTPError as exc:
            raise CoreError("ollama_unreachable",
                            f"Ollama is not answering at {self.base_url}: {exc}", status=503) from exc
        if res.status_code != 200:
            raise CoreError("ollama_error", res.text, status=502)
        return res.json()

    def version(self) -> str:
        return self._get("/api/version").get("version", "?")

    def models(self) -> list[dict]:
        """Modelos descargados: nombre, tamaño en disco, parámetros y cuantización."""
        out = []
        for m in self._get("/api/tags").get("models", []):
            d = m.get("details", {})
            out.append({"name": m["name"], "size": m.get("size", 0),
                        "parameter_size": d.get("parameter_size"),
                        "quantization": d.get("quantization_level"), "family": d.get("family"),
                        "capabilities": m.get("capabilities", [])})
        return sorted(out, key=lambda m: m["size"])

    def running(self) -> list[dict]:
        """Modelos cargados ahora mismo en memoria y cuánto ocupan en la GPU."""
        return [{"name": m["name"], "size": m.get("size", 0), "size_vram": m.get("size_vram", 0),
                 "context_length": m.get("context_length")}
                for m in self._get("/api/ps").get("models", [])]

    def load(self, model: str) -> None:
        """Carga el modelo en la GPU sin generar nada, para que la primera
        pregunta no tenga que esperar a la carga."""
        try:
            res = self._client.post("/api/generate", json={"model": model, "keep_alive": KEEP_ALIVE})
        except httpx.HTTPError as exc:
            raise CoreError("ollama_unreachable",
                            f"Ollama is not answering at {self.base_url}: {exc}", status=503) from exc
        if res.status_code == 404:
            raise CoreError("ollama_model_missing", f"Model {model!r} is not downloaded", status=502,
                            model=model)
        if res.status_code != 200:
            raise CoreError("ollama_error", res.text, status=502)

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """Vectores (embeddings) de varios textos con un modelo de embeddings."""
        try:
            res = self._client.post("/api/embed", json={"model": model, "input": texts,
                                                        "keep_alive": KEEP_ALIVE})
        except httpx.HTTPError as exc:
            raise CoreError("ollama_unreachable",
                            f"Ollama is not answering at {self.base_url}: {exc}", status=503) from exc
        if res.status_code == 404:
            raise CoreError("ollama_model_missing", f"Model {model!r} is not downloaded", status=502,
                            model=model)
        if res.status_code != 200:
            raise CoreError("ollama_error", res.text, status=502)
        return res.json()["embeddings"]

    def unload(self, model: str) -> None:
        """Saca el modelo de la GPU (keep_alive=0). Se vuelve a cargar solo al usarlo."""
        try:
            self._client.post("/api/generate", json={"model": model, "keep_alive": 0})
        except httpx.HTTPError:
            pass

    def unload_all(self) -> list[str]:
        try:
            names = [m["name"] for m in self.running()]
        except CoreError:
            return []
        for n in names:
            self.unload(n)
        return names

    # ------------------------------------------------------------ generación
    def chat_stream(self, model: str, messages: list[dict], options: dict[str, Any] | None = None,
                    think: bool | None = None) -> Iterator[dict]:
        """Pide una respuesta y la devuelve trozo a trozo, tal como llega.

        Cada trozo es un dict de Ollama; el último trae `done: true` y las
        estadísticas (tokens generados, tiempos en nanosegundos...).
        """
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": True,
                                "options": options or {}, "keep_alive": KEEP_ALIVE}
        if think:  # solo se envía si se pide: los modelos sin razonamiento dan error con él
            body["think"] = True
        try:
            with self._client.stream("POST", "/api/chat", json=body) as res:
                if res.status_code != 200:
                    res.read()
                    msg = res.text
                    try:
                        msg = res.json().get("error", msg)
                    except ValueError:
                        pass
                    code = "ollama_model_missing" if res.status_code == 404 else "ollama_error"
                    raise CoreError(code, msg, status=502, model=model)
                for line in res.iter_lines():
                    if line.strip():
                        chunk = json.loads(line)
                        if "error" in chunk:
                            raise CoreError("ollama_error", chunk["error"], status=502)
                        yield chunk
        except httpx.HTTPError as exc:
            raise CoreError("ollama_unreachable",
                            f"Ollama is not answering at {self.base_url}: {exc}", status=503) from exc

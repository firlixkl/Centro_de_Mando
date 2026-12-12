"""Ollama de mentira para las pruebas: responde como el de verdad, sin GPU ni red."""

import json

import httpx

from core.llm import Ollama

ANSWER = ["Usa ", "nmap ", "-sV ", "para ver versiones."]


def fake_embedding(text: str, dims: int = 64) -> list[float]:
    """Bolsa de palabras con hash: textos con palabras en común quedan cerca."""
    import re
    import zlib
    v = [0.0] * dims
    text = text.split("Query: ", 1)[-1]  # la instrucción de las preguntas no cuenta
    for w in re.findall(r"\w+", text.lower()):
        if len(w) > 2:
            v[zlib.crc32(w.encode()) % dims] += 1.0
    return v


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/api/embed":
        body = json.loads(request.content)
        if body["model"] != "qwen3-embedding:0.6b":
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(200, json={"embeddings": [fake_embedding(t) for t in body["input"]]})
    if path == "/api/version":
        return httpx.Response(200, json={"version": "0.0-test"})
    if path == "/api/tags":
        return httpx.Response(200, json={"models": [{
            "name": "qwen3:1.7b", "size": 1_400_000_000,
            "details": {"parameter_size": "2.0B", "quantization_level": "Q4_K_M", "family": "qwen3"}}]})
    if path == "/api/ps":
        return httpx.Response(200, json={"models": [{"name": "qwen3:1.7b", "size": 2_000_000_000,
                                                     "size_vram": 2_000_000_000, "context_length": 4096}]})
    if path == "/api/chat":
        body = json.loads(request.content)
        if body["model"] != "qwen3:1.7b":
            return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
        lines = []
        if body.get("think"):
            lines.append({"message": {"role": "assistant", "content": "", "thinking": "Pienso..."},
                          "done": False})
        lines += [{"message": {"role": "assistant", "content": t}, "done": False} for t in ANSWER]
        lines.append({"message": {"role": "assistant", "content": ""}, "done": True,
                      "done_reason": "stop", "eval_count": 8, "eval_duration": 100_000_000,
                      "prompt_eval_count": 20, "prompt_eval_duration": 10_000_000,
                      "load_duration": 5_000_000, "total_duration": 120_000_000})
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())
    return httpx.Response(404)


def fake_client() -> Ollama:
    return Ollama("http://ollama.test", transport=httpx.MockTransport(handler))


def down_client() -> Ollama:
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)
    return Ollama("http://ollama.test", transport=httpx.MockTransport(refuse))

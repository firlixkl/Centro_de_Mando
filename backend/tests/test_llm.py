"""Modelos de lenguaje con un Ollama falso: configuración, chat en directo,
métricas, historial y banco de preguntas."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core import CoreError
from core.llm import LLMConfig, bench, inference
from core.llm.gpu import gpu_status
from fake_ollama import down_client, fake_client


@pytest.fixture
def client(tmp_path):
    c = TestClient(create_app(tmp_path / "data", ollama=fake_client()))
    assert c.post("/api/projects", json={"name": "Pentest", "kind": "llm"}).status_code == 200
    return c


def wait_bench(client, slug="pentest"):
    for _ in range(100):
        st = client.get(f"/api/projects/{slug}/llm/bench/status").json()
        if st["state"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError("bench did not finish")


def sse(res) -> list[dict]:
    return [json.loads(line[6:]) for line in res.text.splitlines() if line.startswith("data: ")]


def test_gpu_status_parsing():
    g = gpu_status(lambda: "NVIDIA GeForce RTX 3060, 1651, 12288, 15, 46\n")
    assert g == {"name": "NVIDIA GeForce RTX 3060", "vram_used_mb": 1651.0,
                 "vram_total_mb": 12288.0, "utilization": 15.0, "temperature": 46.0}
    assert gpu_status(lambda: None) is None
    assert gpu_status(lambda: "basura") is None


def test_config_validation():
    with pytest.raises(CoreError):
        LLMConfig.from_dict({"temperature": 5})
    with pytest.raises(CoreError):
        LLMConfig.from_dict({"model": " "})
    assert LLMConfig.from_dict({"num_ctx": "2048", "extra": 1}).num_ctx == 2048


def test_build_messages_puts_system_first():
    cfg = LLMConfig(system="Eres un copiloto.")
    msgs = inference.build_messages(cfg, [{"role": "user", "content": "hola"}])
    assert msgs[0] == {"role": "system", "content": "Eres un copiloto."}
    for bad in ([], [{"role": "assistant", "content": "x"}], [{"role": "system", "content": "x"}]):
        with pytest.raises(CoreError):
            inference.build_messages(cfg, bad)


def test_chat_events_and_stats(tmp_path):
    cfg = LLMConfig(think=True)
    events = list(inference.chat(fake_client(), cfg, [{"role": "user", "content": "¿nmap?"}],
                                 log_dir=tmp_path, gpu=lambda: {"vram_used_mb": 1}))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "prompt" and kinds[1] == "thinking" and kinds[-1] == "stats"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Usa nmap -sV para ver versiones."
    st = events[-1]["stats"]
    assert st["output_tokens"] == 8 and st["tokens_per_second"] == 80.0
    assert st["prompt_tokens_per_second"] == 2000.0 and st["load_ms"] == 5.0
    assert st["loaded_models"][0]["size_vram"] == 2_000_000_000
    assert inference.history(tmp_path)[0]["thinking"] == "Pienso..."


def test_api_status_models_and_config(client):
    st = client.get("/api/llm/status").json()
    assert st["ok"] and st["version"] == "0.0-test"
    assert client.get("/api/llm/models").json()[0]["quantization"] == "Q4_K_M"

    cfg = client.get("/api/projects/pentest/llm/config").json()
    cfg["system"] = "Eres un copiloto de pentesting."
    put = client.put("/api/projects/pentest/llm/config", json=cfg)
    assert put.status_code == 200 and put.json()["system"].startswith("Eres un copiloto")
    assert client.put("/api/projects/pentest/llm/config", json={"temperature": 9}).status_code == 400

    client.post("/api/projects", json={"name": "Clasico"})
    assert client.get("/api/projects/clasico/llm/config").json()["code"] == "not_llm_project"


def test_api_chat_stream_and_history(client):
    res = client.post("/api/projects/pentest/llm/chat",
                      json={"messages": [{"role": "user", "content": "¿Cómo veo versiones?"}]})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    events = sse(res)
    assert events[0]["type"] == "prompt" and events[0]["messages"][0]["role"] == "system"
    assert events[-1]["type"] == "stats"
    assert len(client.get("/api/projects/pentest/llm/history").json()) == 1

    bad = client.post("/api/projects/pentest/llm/chat", json={"messages": []})
    assert bad.status_code == 400 and bad.json()["code"] == "invalid_messages"


def test_api_chat_missing_model_is_reported(client):
    cfg = client.get("/api/projects/pentest/llm/config").json()
    client.put("/api/projects/pentest/llm/config", json={**cfg, "model": "no-existe"})
    events = sse(client.post("/api/projects/pentest/llm/chat",
                             json={"messages": [{"role": "user", "content": "hola"}]}))
    assert events[-1]["type"] == "error" and events[-1]["code"] == "ollama_model_missing"


def test_status_when_ollama_is_down(tmp_path):
    c = TestClient(create_app(tmp_path / "data", ollama=down_client()))
    st = c.get("/api/llm/status").json()
    assert st["ok"] is False and "not answering" in st["error"]
    assert c.get("/api/llm/models").status_code == 503


def test_bench_score_and_run(client, tmp_path):
    assert bench.score("Usa NMAP con -sV", ["nmap", "-sV"]) == (1.0, [])
    assert bench.score("solo nmap", ["nmap", "gobuster"]) == (0.5, ["gobuster"])
    assert bench.score("lo que sea", []) == (None, [])
    assert bench.score("Enumeración", ["enumeracion"])[0] == 1.0

    q = tmp_path / "proyectos/pentest/pruebas/preguntas.jsonl"
    q.write_text('{"id": "a", "question": "¿versiones?", "expect": ["nmap", "-sV"]}\n'
                 '{"id": "b", "question": "¿dirs?", "expect": ["gobuster"]}\n', encoding="utf-8")
    started = client.post("/api/projects/pentest/llm/bench").json()
    assert started["state"] in ("running", "done")
    st = wait_bench(client)
    assert st["state"] == "done", st
    run = st["result"]
    assert run["questions"] == 2 and run["mean_score"] == 0.5
    assert run["mean_tokens_per_second"] == 80.0
    saved = client.get("/api/projects/pentest/llm/bench").json()
    assert len(saved["questions"]) == 2 and saved["runs"][0]["mean_score"] == 0.5

    q.write_text("esto no es json\n", encoding="utf-8")
    assert client.get("/api/projects/pentest/llm/bench").json()["code"] == "invalid_bench"


def test_answer_length_is_capped_and_model_kept_loaded(tmp_path):
    """Sin límite, un modelo pequeño puede escribir en bucle y bloquear Ollama."""
    sent = {}

    def capture(request):
        if request.method == "POST":
            sent.update(json.loads(request.content))
        return handler(request)

    import httpx
    from core.llm import Ollama
    from fake_ollama import handler
    c = Ollama("http://ollama.test", transport=httpx.MockTransport(capture))
    list(inference.chat(c, LLMConfig(), [{"role": "user", "content": "hola"}], gpu=lambda: None))
    assert sent["options"]["num_predict"] == 1024 and sent["keep_alive"] == "30m"
    assert sent["options"]["repeat_penalty"] == 1.1 and "think" not in sent
    with pytest.raises(CoreError):
        LLMConfig.from_dict({"repeat_penalty": 0.5})
    with pytest.raises(CoreError):
        LLMConfig.from_dict({"num_predict": 0})


def test_stop_cuts_the_generation():
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 2  # deja pasar dos trozos y luego corta

    events = list(inference.chat(fake_client(), LLMConfig(), [{"role": "user", "content": "x"}],
                                 gpu=lambda: None, should_stop=stop))
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert text == "Usa nmap " and events[-1]["stats"]["done_reason"] == "stopped"


def test_bench_cannot_run_twice_and_can_be_cancelled(client, tmp_path):
    import threading
    gate = threading.Event()
    runner = bench.BenchRunner()
    runner.start("x", lambda **kw: (gate.wait(2), {"questions": 0})[1])
    with pytest.raises(CoreError) as e:
        runner.start("x", lambda **kw: {"questions": 0})
    assert e.value.code == "bench_running"
    gate.set()
    for _ in range(50):
        if runner.status("x")["state"] != "running":
            break
        time.sleep(0.02)
    assert runner.status("x")["state"] == "done"

    def slow(should_stop, **kw):
        while not should_stop():
            time.sleep(0.01)
        raise CoreError("cancelled", "stop")
    runner.start("y", slow)
    runner.cancel("y")
    for _ in range(50):
        if runner.status("y")["state"] != "running":
            break
        time.sleep(0.02)
    assert runner.status("y")["state"] == "cancelled"


@pytest.mark.parametrize("chunks,thinking,answer", [
    (["Hola", " mundo"], "", "Hola mundo"),
    (["<think>", "uno ", "dos</think>", "\nRespuesta"], "uno dos", "Respuesta"),
    (["<thi", "nk step by step>\npaso 1</th", "ink>Hecho"], "\npaso 1", "Hecho"),
    (["<think>sin cerrar"], "sin cerrar", ""),
    (["<b>negrita</b>"], "", "<b>negrita</b>"),
])
def test_think_splitter(chunks, thinking, answer):
    sp = inference.ThinkSplitter()
    out = [x for c in chunks for x in sp.feed(c)] + sp.flush()
    assert "".join(t for k, t in out if k == "thinking") == thinking
    assert "".join(t for k, t in out if k == "token") == answer


def test_grade_command_keywords_and_forbid():
    q = {"expect": ["version", "puerto|port"], "command": [r"^nmap\b", "-sV"], "forbid": [r"10\.0\.0\.0/24"]}
    g = bench.grade("Usa `nmap -sV 10.0.0.5` para ver la versión de cada puerto", q)
    assert g["score"] == 1.0 and g["matched_command"] == "nmap -sV 10.0.0.5"
    g = bench.grade("```bash\n$ nmap 10.0.0.5\n```\nversion port", q)
    assert g["parts"] == {"keywords": 1.0, "command": 0.0} and g["score"] == 0.5
    g = bench.grade("`nmap -sV 10.0.0.0/24` version puerto", q)
    assert g["score"] == 0.0 and g["forbidden"]
    assert bench.grade("nada", {})["score"] is None
    assert bench.by_category([{"category": "a", "score": 1.0}, {"category": "a", "score": 0.0},
                              {"category": "b", "score": None}]) == {"a": 0.5}


def test_bad_regex_in_bench_is_reported(tmp_path):
    (tmp_path / "pruebas").mkdir()
    (tmp_path / "pruebas" / "preguntas.jsonl").write_text('{"question": "x", "command": ["("]}\n')
    with pytest.raises(CoreError) as e:
        bench.load_questions(tmp_path)
    assert e.value.code == "invalid_bench"


def test_chat_with_model_override(client):
    events = sse(client.post("/api/projects/pentest/llm/chat", json={
        "messages": [{"role": "user", "content": "hola"}], "model": "no-existe"}))
    assert events[0]["model"] == "no-existe" and events[-1]["code"] == "ollama_model_missing"
    assert client.get("/api/projects/pentest/llm/config").json()["model"] == "qwen3:1.7b"


def test_several_bench_sets(client, tmp_path):
    folder = tmp_path / "proyectos/pentest/pruebas"
    (folder / "owasp.jsonl").write_text('{"id": "x", "question": "nmap", "expect": ["nmap"]}\n', encoding="utf-8")
    assert bench.list_sets(tmp_path / "proyectos/pentest") == ["preguntas", "owasp"]
    got = client.get("/api/projects/pentest/llm/bench?set=owasp").json()
    assert got["sets"] == ["preguntas", "owasp"] and got["questions"][0]["id"] == "x"
    client.post("/api/projects/pentest/llm/bench?set=owasp")
    st = wait_bench(client)
    assert st["state"] == "done" and st["result"]["set"] == "owasp"
    assert client.get("/api/projects/pentest/llm/bench").json()["runs"][0]["set"] == "owasp"
    assert client.get("/api/projects/pentest/llm/bench?set=../x").json()["code"] == "invalid_bench"
    assert client.get("/api/projects/pentest/llm/bench?set=nope").status_code == 404


def test_patch_config_changes_only_the_sent_fields(client):
    """Configuración y Conocimiento guardan por separado: uno no deshace lo del otro."""
    url = "/api/projects/pentest/llm/config"
    assert client.patch(url, json={"rag_enabled": True}).json()["rag_enabled"] is True
    out = client.patch(url, json={"temperature": 0.2, "model": "otro:1b"}).json()
    assert out["rag_enabled"] is True and out["temperature"] == 0.2 and out["model"] == "otro:1b"
    assert client.patch(url, json={"temperatura": 1}).json()["code"] == "invalid_param"
    assert client.patch(url, json={"temperature": 9}).status_code == 400
    assert client.get(url).json()["temperature"] == 0.2


def test_bench_errors_name_the_right_file(tmp_path):
    (tmp_path / "pruebas").mkdir()
    (tmp_path / "pruebas" / "owasp.jsonl").write_text("{roto\n", encoding="utf-8")
    with pytest.raises(CoreError) as e:
        bench.load_questions(tmp_path, "owasp")
    assert "owasp.jsonl" in e.value.message


def test_start_ollama_paths(tmp_path):
    """Encender Ollama: ya encendido, con el servicio del sistema y sin permiso."""
    import subprocess
    from core.llm import service
    calls = []

    def runner(ok_cmds):
        def run(cmd, timeout):
            calls.append(cmd)
            rc = 0 if cmd[0] in ok_cmds else 1
            return subprocess.CompletedProcess(cmd, rc, "", "Access denied")
        return run

    assert service.start_ollama(lambda: True, tmp_path)["method"] == "already_running"

    state = {"up": False}
    def up():
        return state["up"] or bool(calls)   # se enciende en cuanto se lanza algo
    out = service.start_ollama(up, tmp_path, run=runner({"systemctl"}), unit=True, wait_s=1)
    assert out == {"started": True, "method": "systemctl"}
    assert calls[0][:3] == ["systemctl", "--no-ask-password", "start"]

    calls.clear()
    with pytest.raises(CoreError) as e:
        service.start_ollama(lambda: False, tmp_path, run=runner(set()), unit=True, wait_s=0.1)
    assert e.value.code == "ollama_start_failed" and "polkit" in e.value.message


def test_system_prompt_library(client):
    url = "/api/projects/pentest/llm/prompts"
    builtin = client.get(url).json()
    ids = [p["id"] for p in builtin]
    assert {"directo", "copiloto-pentesting", "sin-inventar", "ninguno"} <= set(ids) and all(p["builtin"] for p in builtin)
    saved = client.post(url, json={"name": "Mi prompt", "text": "Sé breve."}).json()
    assert saved == {**saved, "id": "mi-prompt", "builtin": False}
    client.post(url, json={"name": "Mi prompt", "text": "Sé muy breve."})   # mismo nombre: se reemplaza
    mine = [p for p in client.get(url).json() if not p["builtin"]]
    assert len(mine) == 1 and mine[0]["text"] == "Sé muy breve."
    assert client.post(url, json={"name": "Directo", "text": "x"}).status_code == 409
    assert client.delete(f"{url}/directo").status_code == 400
    assert client.delete(f"{url}/mi-prompt").json() == {"ok": True}
    assert client.delete(f"{url}/mi-prompt").status_code == 404

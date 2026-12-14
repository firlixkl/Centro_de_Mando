"""«Ver por dentro» con un modelo Qwen3 diminuto y aleatorio (sin descargas ni GPU)."""

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.viz.projection import pca3

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class CharTokenizer:
    """Tokenizador de juguete: un id por carácter (módulo el vocabulario)."""
    eos_token_id = 0
    pad_token_id = 0

    def __init__(self, vocab=64):
        self.vocab = vocab

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_):
        return "".join(f"[{m['role']}]{m['content']}" for m in msgs) + "[assistant]"

    def __call__(self, text, return_tensors=None):
        ids = [1 + (ord(c) % (self.vocab - 1)) for c in text]
        return {"input_ids": torch.tensor([ids])}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(97 + (int(i) % 26)) for i in ids)


@pytest.fixture(scope="module")
def engine():
    from core.viz.engine import VizEngine
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=256)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg)
    model.config._attn_implementation = "eager"
    e = VizEngine()
    e.use(model, CharTokenizer(), "tiny-qwen3")
    return e


def test_pca3_shapes():
    coords, explained = pca3([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert len(coords) == 4 and all(len(c) == 3 for c in coords)
    assert abs(sum(explained) - 1) < 0.01 and max(abs(v) for c in coords for v in c) <= 1.0


def test_analyze_returns_every_view(engine):
    r = engine.analyze("hola nmap", system="Eres un copiloto", max_new_tokens=5)
    L, T = r["layers"], len(r["tokens"])
    assert L == 3 and r["heads"] == 4 and any(t["answer"] for t in r["tokens"])
    assert len(r["layer_change"]) == L and len(r["layer_change"][0]) == T
    assert len(r["mlp_activity"]) == L and len(r["mlp_activity"][0]) == T
    assert len(r["logit_lens"]) == L + 1 and len(r["logit_lens"][0]["top"]) == 3
    assert r["top_neurons"][0]["relative"] >= r["top_neurons"][-1]["relative"]
    assert len(r["attention"]) == T and abs(sum(r["attention"][-1]) - 1) < 0.02  # cada fila suma 1

    one_head = engine.attention(0, 2)
    assert one_head["head"] == 2 and len(one_head["matrix"]) == T


def test_api_status_analyze_and_projection(tmp_path, engine):
    client = TestClient(create_app(tmp_path / "data", viz_engine=engine))
    client.post("/api/projects", json={"name": "Pentest", "kind": "llm"})
    (tmp_path / "proyectos/pentest/pruebas/preguntas.jsonl").write_text(
        '{"question": "uno", "category": "a"}\n{"question": "dos", "category": "b"}\n', encoding="utf-8")
    st = client.get("/api/viz/status").json()
    assert st["installed"] and st["state"] == "ready" and st["layers"] == 3

    r = client.post("/api/projects/pentest/viz/analyze", json={"prompt": "hola", "max_new_tokens": 3})
    assert r.status_code == 200, r.text
    assert client.get("/api/viz/attention?layer=1").json()["layer"] == 1
    assert client.get("/api/viz/attention?layer=99").json()["code"] == "invalid_param"

    assert r.json()["rag"] == []   # sin pedir el RAG no se añade nada
    r = client.post("/api/projects/pentest/viz/analyze", json={"prompt": "hola", "max_new_tokens": 2,
                                                                "use_rag": True})
    assert r.status_code == 200 and r.json()["rag"] == []   # RAG apagado en el proyecto

    p = client.post("/api/projects/pentest/viz/projection", json={"extra": ["tres"]}).json()
    assert len(p["points"]) == 3 and {pt["category"] for pt in p["points"]} == {"a", "b", "tus preguntas"}

    # Las preguntas de los demás bancos también salen, con el nombre del banco delante.
    (tmp_path / "proyectos/pentest/pruebas/owasp.jsonl").write_text(
        '{"question": "cuatro", "category": "c"}\n{"question": "uno", "category": "a"}\n', encoding="utf-8")
    p = client.post("/api/projects/pentest/viz/projection", json={}).json()
    assert {pt["category"] for pt in p["points"]} == {"a", "b", "owasp · c"} and len(p["points"]) == 3


def test_prompt_too_long_is_refused(engine):
    from core import CoreError
    from core.viz import engine as eng
    with pytest.raises(CoreError) as e:
        engine.analyze("x" * (eng.MAX_PROMPT_TOKENS + 10))
    assert e.value.code == "viz_prompt_too_long"


def test_unsupported_architecture_is_refused():
    from core import CoreError
    from core.viz.engine import VizEngine
    gpt2 = transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=32))
    with pytest.raises(CoreError) as e:
        VizEngine().use(gpt2, CharTokenizer())
    assert e.value.code == "viz_unsupported_arch"


def test_load_refuses_pickle_and_remote_code(monkeypatch):
    """Al cargar de internet: solo safetensors y nunca código del repositorio."""
    import threading
    from core.viz.engine import VizEngine
    seen, done = {}, threading.Event()

    class Fake:
        @staticmethod
        def from_pretrained(model_id, **kw):
            seen[model_id] = kw
            if "dtype" in kw:
                done.set()
                raise RuntimeError("stop")
            return CharTokenizer()

    from core.viz import engine as eng
    monkeypatch.setattr(eng, "_loaders", lambda: (Fake, Fake))
    e = VizEngine()
    e.load("someone/model")
    assert done.wait(5), (e.state, e.error, seen)
    kw = seen["someone/model"]
    assert kw["use_safetensors"] is True and kw["trust_remote_code"] is False
    for _ in range(50):
        if e.state == "error":
            break
        threading.Event().wait(0.02)
    assert e.state == "error" and "stop" in e.error

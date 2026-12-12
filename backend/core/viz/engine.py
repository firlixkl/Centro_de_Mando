"""Motor de visualización: carga un modelo de Hugging Face y lo «abre».

Conceptos (para quien empieza):
- Un modelo de lenguaje es una pila de capas. Cada token (trozo de palabra) es
  un vector de miles de números que cada capa va modificando.
- Activación: el valor que sale de una neurona para un token. Las neuronas que
  más se activan son los «nodos con más tráfico».
- Atención: en cada capa, cada token «mira» a los anteriores para decidir qué
  información recoger. La matriz de atención dice cuánto mira cada uno a cada otro.
- Logit lens: aplicar la salida del modelo a mitad de la pila para ver qué
  palabra «diría» si terminara en esa capa. Enseña cómo se va formando la respuesta.
- Proyección 3D: cada pregunta acaba siendo un vector enorme; con PCA se
  reduce a 3 números para dibujar qué preguntas «ve» parecidas el modelo.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from ..errors import CoreError

MAX_TOKENS_SHOWN = 160      # tokens que se dibujan (los últimos)
MAX_PROMPT_TOKENS = 1024    # la atención crece con el cuadrado de los tokens: con más, no cabe en memoria
MAX_NEW_TOKENS = 64
TOP_NEURONS = 24


def _round(x, nd=4):
    return [round(float(v), nd) for v in x]


def _loaders():
    """Clases de transformers que cargan tokenizador y modelo (las pruebas las sustituyen)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoTokenizer, AutoModelForCausalLM


def check_architecture(model) -> None:
    """El análisis sabe leer modelos tipo Llama/Qwen/Gemma/Mistral
    (model.model.layers[i].mlp.down_proj, model.model.norm, lm_head)."""
    try:
        layers = model.model.layers
        _ = layers[0].mlp.down_proj, model.model.norm, model.lm_head
    except (AttributeError, IndexError, TypeError) as exc:
        raise CoreError("viz_unsupported_arch",
                        f"Unsupported architecture {type(model).__name__}: "
                        "use a Llama/Qwen/Gemma/Mistral-style model") from exc


class VizEngine:
    """Un modelo cargado cada vez (en la GPU si hay). Thread-safe con un candado."""

    def __init__(self) -> None:
        self.state = "idle"          # idle | loading | ready | error
        self.model_id: str | None = None
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.device: str | None = None
        self._model = None
        self._tok = None
        self._lock = threading.Lock()
        self._last: dict[str, Any] | None = None   # tensores del último análisis (para la atención)

    # ------------------------------------------------------------- carga
    def status(self) -> dict:
        info = {"state": self.state, "model": self.model_id, "error": self.error,
                "load_seconds": self.load_seconds, "device": self.device}
        if self._model is not None:
            cfg = self._model.config
            info.update(layers=cfg.num_hidden_layers, hidden=cfg.hidden_size,
                        heads=cfg.num_attention_heads, intermediate=getattr(cfg, "intermediate_size", None),
                        parameters=sum(p.numel() for p in self._model.parameters()))
        return info

    def use(self, model, tokenizer, model_id: str = "custom") -> None:
        """Usar un modelo ya construido (las pruebas usan uno diminuto)."""
        check_architecture(model)
        model.eval()
        self._model, self._tok, self.model_id = model, tokenizer, model_id
        self.device = str(next(model.parameters()).device)
        self.state, self.error = "ready", None

    def load(self, model_id: str, free_vram=lambda: None) -> dict:
        """Descarga (la primera vez) y carga el modelo en segundo plano.

        `free_vram` se llama antes de cargar: la API la usa para sacar de la GPU
        los modelos de Ollama, que compiten por la misma memoria."""
        with self._lock:
            if self.state == "loading":
                raise CoreError("viz_busy", "A model is already loading", status=409)
            self.state, self.model_id, self.error = "loading", model_id, None

        def work():
            t0 = time.perf_counter()
            with self._lock:   # que no se suelte el modelo en mitad de un análisis
                self._release()
            free_vram()
            try:
                import torch
                AutoTokenizer, AutoModelForCausalLM = _loaders()
                # Seguridad al cargar pesos de internet:
                # - trust_remote_code=False: nunca se ejecuta código Python del repositorio.
                # - use_safetensors=True: solo .safetensors (datos puros); se rechazan los
                #   .bin/.pt, que son pickle y podrían ejecutar código al abrirlos.
                tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
                cuda = torch.cuda.is_available()
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.bfloat16 if cuda else torch.float32,
                    device_map="cuda" if cuda else None, trust_remote_code=False,
                    use_safetensors=True,
                    attn_implementation="eager")  # «eager» para poder leer la atención
                check_architecture(model)
                with self._lock:
                    self._model = self._tok = None
                    if cuda:
                        torch.cuda.empty_cache()
                    self.use(model, tok, model_id)
                    self.load_seconds = round(time.perf_counter() - t0, 1)
            except Exception as exc:  # noqa: BLE001 - que llegue a la interfaz
                msg = exc.message if isinstance(exc, CoreError) else f"{type(exc).__name__}: {exc}"
                model = None  # noqa: F841 - soltar la referencia local antes de liberar
                with self._lock:
                    self.state, self.error = "error", msg
                    self._release()  # que un intento fallido no deje memoria ocupada

        threading.Thread(target=work, name="viz-load", daemon=True).start()
        return self.status()

    def _release(self) -> None:
        """Suelta el modelo y devuelve la memoria de la GPU."""
        import gc
        self._model = self._tok = self._last = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def unload(self) -> dict:
        with self._lock:
            self._release()
            self.state, self.model_id = "idle", None
        return self.status()

    def _ready(self):
        if self.state != "ready" or self._model is None:
            raise CoreError("viz_not_loaded", "Load a model first", status=409)
        return self._model, self._tok

    # --------------------------------------------------------- utilidades
    def _encode(self, prompt: str, system: str | None):
        import torch
        model, tok = self._model, self._tok
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except Exception:  # noqa: BLE001 - tokenizador sin plantilla de chat
            text = prompt
        ids = tok(text, return_tensors="pt")["input_ids"]
        ids = ids if isinstance(ids, torch.Tensor) else torch.tensor(ids)
        if ids.shape[-1] > MAX_PROMPT_TOKENS:
            raise CoreError("viz_prompt_too_long",
                            f"The prompt has {ids.shape[-1]} tokens; the limit is {MAX_PROMPT_TOKENS}",
                            tokens=int(ids.shape[-1]), limit=MAX_PROMPT_TOKENS)
        return ids.to(next(model.parameters()).device)

    def _piece(self, token_id: int) -> str:
        return self._tok.decode([int(token_id)])

    # ------------------------------------------------------------ análisis
    def analyze(self, prompt: str, system: str | None = None, max_new_tokens: int = 40) -> dict:
        import torch
        if not prompt.strip():
            raise CoreError("invalid_messages", "Empty prompt")
        max_new_tokens = max(1, min(int(max_new_tokens), MAX_NEW_TOKENS))
        with self._lock:
            model, tok = self._ready()
            ids = self._encode(prompt, system)
            n_prompt = ids.shape[1]
            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", 0))
            gen_ms = round((time.perf_counter() - t0) * 1000, 1)
            full = gen[:, : n_prompt + max_new_tokens]

            # Capturar la entrada de down_proj = activación de cada neurona del MLP.
            layers = model.model.layers
            acts: list[torch.Tensor] = [None] * len(layers)  # type: ignore[list-item]
            hooks = [layer.mlp.down_proj.register_forward_pre_hook(
                (lambda i: lambda _m, inp: acts.__setitem__(i, inp[0][0].float().cpu()))(i))
                for i, layer in enumerate(layers)]
            # La última salida que da transformers ya viene normalizada (otra escala):
            # se guarda la salida real de la última capa, antes de esa normalización.
            last_raw: list = []

            def keep_last(_m, _inp, output):
                last_raw.append((output[0] if isinstance(output, tuple) else output)[0].float().cpu())

            hooks.append(layers[-1].register_forward_hook(keep_last))
            try:
                with torch.no_grad():
                    out = model(full, output_hidden_states=True, output_attentions=True)
            finally:
                for h in hooks:
                    h.remove()

            hs = [h[0].float().cpu() for h in out.hidden_states]          # L+1 x [T, D]
            if last_raw:
                hs[-1] = last_raw[-1]
            att = [a[0].float().cpu() for a in out.attentions]            # L x [H, T, T]
            T = full.shape[1]
            start = max(0, T - MAX_TOKENS_SHOWN)
            token_ids = full[0].tolist()
            tokens = [{"text": self._piece(t), "answer": i >= n_prompt} for i, t in enumerate(token_ids)][start:]

            # 1) Mapa de calor: qué parte del vector de cada token ha escrito esta capa.
            # Se divide por el tamaño DESPUÉS de la capa: así va de 0 (no lo toca) a
            # ~1 (lo reescribe entero) y la primera capa no se dispara (la entrada,
            # los embeddings, es muy pequeña comparada con lo que viene después).
            change = []
            for l in range(1, len(hs)):
                delta = (hs[l] - hs[l - 1]).norm(dim=-1) / (hs[l].norm(dim=-1) + 1e-6)
                change.append(_round(delta[start:], 3))

            # 2) Actividad del MLP por capa y token, y neuronas más usadas en la respuesta.
            ans = slice(n_prompt, T) if T > n_prompt else slice(0, T)
            mlp_activity = [_round(a.abs().mean(dim=-1)[start:], 4) for a in acts]
            per_layer = torch.stack([a[ans].abs().mean(dim=0) for a in acts])   # [L, I]
            # Las últimas capas tienen valores mucho mayores: para que no copen la
            # lista, cada neurona se compara con la media de su capa («cuántas veces
            # más trabaja que una neurona normal de esa capa»).
            relative = per_layer / (per_layer.mean(dim=1, keepdim=True) + 1e-6)
            flat = relative.flatten()
            order = torch.argsort(flat, descending=True).tolist()
            I = per_layer.shape[1]
            # Como mucho 2 por capa: las últimas capas tienen neuronas gigantes y,
            # si no, coparían la lista entera.
            picked, per = [], {}
            for idx in order:
                l = idx // I
                if per.get(l, 0) < 2:
                    picked.append(idx)
                    per[l] = per.get(l, 0) + 1
                if len(picked) >= TOP_NEURONS:
                    break
            neurons = []
            for idx in picked:
                v = float(flat[idx])
                l, n = divmod(idx, I)
                col = acts[l][:, n]
                best = torch.topk(col.abs(), k=min(5, T)).indices.tolist()
                neurons.append({"layer": l, "neuron": n, "relative": round(v, 2),
                                "mean_abs": round(float(per_layer[l, n]), 4),
                                "top_tokens": [{"text": self._piece(token_ids[j]), "value": round(float(col[j]), 3),
                                                "answer": j >= n_prompt} for j in best]})

            # 3) Logit lens: qué token predice cada capa en la última posición del prompt.
            lens = []
            norm, head = model.model.norm, model.lm_head
            dev, dt = next(model.parameters()).device, next(model.parameters()).dtype
            with torch.no_grad():
                for l, h in enumerate(hs):   # hs: la última ya es la salida sin normalizar
                    vec = h[n_prompt - 1].to(dev, dt)
                    probs = torch.softmax(head(norm(vec)).float(), dim=-1)
                    p, ix = torch.topk(probs, 3)
                    lens.append({"layer": l, "top": [{"text": self._piece(i), "p": round(float(q), 4)}
                                                     for q, i in zip(p.tolist(), ix.tolist())]})

            # 4) Atención: se guarda para pedir capa a capa; resumen por capa (entropía media).
            self._last = {"att": att, "start": start}
            mid = len(att) // 2
            default_att = self._attention(mid, None)
            entropy = []
            for a in att:
                ent = -(a.clamp_min(1e-9).log() * a).sum(-1).mean(-1)  # [H]
                entropy.append(_round(ent, 3))

        answer = tok.decode(full[0, n_prompt:].tolist(), skip_special_tokens=True)
        return {
            "model": self.model_id, "prompt": prompt, "answer": answer, "generate_ms": gen_ms,
            "n_prompt": n_prompt, "n_tokens": T, "shown_from": start, "tokens": tokens,
            "layers": len(att), "heads": att[0].shape[0],
            "layer_change": change, "mlp_activity": mlp_activity, "top_neurons": neurons,
            "logit_lens": lens, "head_entropy": entropy,
            "attention": default_att["matrix"],
            "attention_layer": mid,
        }

    def attention(self, layer: int, head: int | None) -> dict:
        """Matriz de atención de una capa (media de cabezas o una cabeza)."""
        with self._lock:
            return self._attention(layer, head)

    def _attention(self, layer: int, head: int | None) -> dict:
        if not self._last:
            raise CoreError("viz_no_analysis", "Analyze a prompt first", status=409)
        att, start = self._last["att"], self._last["start"]
        if not 0 <= layer < len(att):
            raise CoreError("invalid_param", "Layer out of range", param="layer")
        a = att[layer]
        if head is None:
            m = a.mean(0)
        elif 0 <= head < a.shape[0]:
            m = a[head]
        else:
            raise CoreError("invalid_param", "Head out of range", param="head")
        m = m[start:, start:]
        return {"layer": layer, "head": head, "matrix": [_round(r, 3) for r in m.tolist()]}

    # ------------------------------------------------------------ proyección
    def embed(self, texts: list[str], system: str | None = None) -> tuple[list[list[float]], int]:
        """Vector de cada texto: estado oculto del último token del prompt en una capa
        a 2/3 de profundidad (suele separar mejor los temas que la última)."""
        import torch
        with self._lock:
            model, _ = self._ready()
            n_layers = model.config.num_hidden_layers
            layer = max(1, (2 * n_layers) // 3)
            vecs = []
            with torch.no_grad():
                for t in texts:
                    out = model(self._encode(t, system), output_hidden_states=True)
                    vecs.append(out.hidden_states[layer][0, -1].float().cpu().tolist())
        return vecs, layer

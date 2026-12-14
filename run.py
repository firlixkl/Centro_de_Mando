#!/usr/bin/env python3
"""Lanzador del centro de mando. Un solo comando:

    python3 run.py          instala lo necesario (solo la 1.ª vez) y arranca todo
    python3 run.py test     ejecuta las pruebas automáticas del backend
    python3 run.py setup    solo instala dependencias
    python3 run.py nuevo "Nombre" [--llm] [--objetivo "..."]   crea un proyecto
    python3 run.py proyectos                                   lista los proyectos
    python3 run.py setup-viz    instala lo opcional para «Ver por dentro» (PyTorch, ~3 GB)

Solo usa la biblioteca estándar de Python, así que funciona en Linux, macOS
y Windows sin bash.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
VENV = BACKEND / ".venv"
IS_WINDOWS = os.name == "nt"
VENV_PY = VENV / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
NPM = shutil.which("npm.cmd" if IS_WINDOWS else "npm")
API_PORT = int(os.environ.get("CDM_API_PORT", 8000))
UI_PORT = int(os.environ.get("CDM_UI_PORT", 5173))


def say(msg: str) -> None:
    print(f"\033[36m[centro]\033[0m {msg}", flush=True)


def fail(msg: str) -> None:
    print(f"\033[31m[centro] {msg}\033[0m", file=sys.stderr)
    sys.exit(1)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp_ok(stamp: Path, source: Path) -> bool:
    return stamp.exists() and stamp.read_text() == digest(source)


def setup_backend() -> None:
    req = BACKEND / "requirements.txt"
    stamp = VENV / ".installed"
    if not VENV_PY.exists():
        say("Creando entorno virtual de Python (solo la primera vez)...")
        try:
            venv.EnvBuilder(with_pip=True).create(VENV)
        except Exception as exc:  # p. ej. falta python3-venv en Debian/Ubuntu
            fail(f"No se pudo crear el entorno virtual: {exc}\n"
                 "En Debian/Ubuntu instala el paquete: sudo apt install python3-venv")
    if not stamp_ok(stamp, req):
        say("Instalando dependencias de Python...")
        subprocess.run([str(VENV_PY), "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
        subprocess.run([str(VENV_PY), "-m", "pip", "install", "-r", str(req)], check=True)
        stamp.write_text(digest(req))


def setup_frontend() -> None:
    if NPM is None:
        fail("No encuentro npm. Instala Node.js 20 o superior: https://nodejs.org")
    stamp = FRONTEND / "node_modules" / ".installed"
    if not stamp_ok(stamp, FRONTEND / "package.json"):
        say("Instalando dependencias del frontend (solo la primera vez)...")
        subprocess.run([NPM, "install"], cwd=FRONTEND, check=True)
        stamp.write_text(digest(FRONTEND / "package.json"))


def port_in_use(port: int) -> bool:
    import socket
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family) as s:
                s.settimeout(0.3)
                if s.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            pass
    return False


def pick_port(port: int, env_name: str, what: str) -> int:
    """Si el puerto está ocupado por otro programa: con el puerto elegido a mano
    se para con un mensaje claro; si es el de por defecto, se busca uno libre."""
    if not port_in_use(port):
        return port
    if env_name in os.environ:
        fail(f"El puerto {port} ({what}) ya lo está usando otro programa.\n"
             f"Cierra ese programa o elige otro puerto, por ejemplo: {env_name}={port + 1} python3 run.py")
    for candidate in range(port + 1, port + 50):
        if not port_in_use(candidate):
            say(f"El puerto {port} ({what}) está ocupado por otro programa; uso el {candidate}.")
            return candidate
    fail(f"No encuentro un puerto libre para {what} entre {port} y {port + 49}.")


def wait_for_backend(port: int, proc: subprocess.Popen, timeout: float = 60) -> bool:
    """Espera a que responda NUESTRA API (no otro programa en el mismo puerto)."""
    import json
    import urllib.request
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                if json.load(r).get("app") == "centro-de-mando":
                    return True
        except (OSError, ValueError):
            pass
        time.sleep(0.3)
    return False


def stop(procs: list[subprocess.Popen]) -> None:
    """Para cada proceso y sus hijos (npm lanza vite como hijo: que no quede huérfano)."""
    for p in procs:
        if p.poll() is None:
            if IS_WINDOWS:
                p.terminate()
            else:
                try:
                    os.killpg(p.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if IS_WINDOWS:
                p.kill()
            else:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


# ------------------------------------------------------------------ Ollama
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = f"http://{OLLAMA_URL}"


def ollama_get(path: str, timeout: float = 2):
    import json
    import urllib.request
    with urllib.request.urlopen(f"{OLLAMA_URL}{path}", timeout=timeout) as r:
        return json.load(r)


def ollama_up() -> bool:
    try:
        ollama_get("/api/version")
        return True
    except (OSError, ValueError):
        return False


def llm_models() -> tuple[list[str], list[str]]:
    """Modelos que usan los proyectos de modelo de lenguaje (config/llm.json):
    los que responden y los de embeddings de los proyectos que usan el RAG o
    tienen documentos en `conocimiento/` para usarlo."""
    import json
    models: list[str] = []
    embed: list[str] = []
    for cfg in sorted((ROOT / "proyectos").glob("*/config/llm.json")):
        try:
            raw = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        model = raw.get("model")
        if model and model not in models:
            models.append(model)
        em = raw.get("embed_model") or "qwen3-embedding:0.6b"
        docs = cfg.parent.parent / "conocimiento"
        has_docs = docs.is_dir() and any(f.suffix in (".md", ".txt") for f in docs.iterdir())
        if (raw.get("rag_enabled") or has_docs) and em not in embed:
            embed.append(em)
    return models, embed


def prepare_llm() -> None:
    """Deja listo lo que necesitan los proyectos de modelo de lenguaje:
    Ollama en marcha, sus modelos (y los de embeddings del RAG) descargados y el
    primero ya cargado en la GPU.
    Si algo falla se avisa, pero el resto de Centro de mando arranca igual."""
    models, embed = llm_models()
    if not models:
        return
    exe = shutil.which("ollama")
    if not ollama_up():
        if exe is None:
            say("Aviso: no encuentro Ollama, así que los proyectos de modelo de lenguaje no podrán responder.\n"
                "         Instálalo con: curl -fsSL https://ollama.com/install.sh | sh")
            return
        # Mismo código que el botón «Encender» de la web: si Ollama es un servicio del
        # sistema se arranca con systemctl (lanzar «ollama serve» a mano no vería sus modelos).
        sys.path.insert(0, str(BACKEND))
        from core.errors import CoreError
        from core.llm.service import start_ollama
        say("Ollama no está en marcha: lo arranco.")
        try:
            start_ollama(ollama_up, ROOT / "data", wait_s=30)
        except CoreError as exc:
            say(f"Aviso: Ollama no ha arrancado: {exc.message}")
            return
    try:
        have = {m["name"] for m in ollama_get("/api/tags").get("models", [])}
    except (OSError, ValueError):
        have = set()
    for model in models + [e for e in embed if e not in models]:
        if model not in have and f"{model}:latest" not in have:
            if exe is None:
                say(f"Aviso: falta el modelo {model} y no tengo el comando ollama para descargarlo.")
                continue
            say(f"Descargando el modelo {model} (solo la primera vez)...")
            if subprocess.run([exe, "pull", model]).returncode != 0:
                say(f"Aviso: no se pudo descargar {model}.")

    def warm_up(model: str) -> None:
        import json
        import urllib.request
        body = json.dumps({"model": model, "keep_alive": "30m"}).encode()
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=120).read()
            say(f"Modelo {model} cargado en la GPU y listo para responder.")
        except OSError as exc:
            say(f"Aviso: no se pudo cargar {model}: {exc}")

    import threading
    threading.Thread(target=warm_up, args=(models[0],), daemon=True).start()


def start() -> None:
    setup_backend()
    setup_frontend()
    prepare_llm()
    api_port = pick_port(API_PORT, "CDM_API_PORT", "API")
    ui_port = pick_port(UI_PORT, "CDM_UI_PORT", "interfaz")
    env = {**os.environ, "CDM_API_PORT": str(api_port)}
    group = {} if IS_WINDOWS else {"start_new_session": True}
    procs: list[subprocess.Popen] = []
    try:
        api = subprocess.Popen(
            [str(VENV_PY), "-m", "uvicorn", "--factory", "api.main:create_app",
             "--host", "127.0.0.1", "--port", str(api_port), "--reload"],
            cwd=BACKEND, env=env, **group)
        procs.append(api)
        if not wait_for_backend(api_port, api):
            fail(f"La API no ha arrancado en el puerto {api_port}. Mira el error de arriba.")
        procs.append(subprocess.Popen(
            [NPM, "run", "dev", "--", "--port", str(ui_port), "--strictPort"],
            cwd=FRONTEND, env=env, **group))
        url = f"http://localhost:{ui_port}"
        if wait_for_port(ui_port):
            say(f"Listo: interfaz en {url}  ·  API en http://localhost:{api_port}/docs")
            say("Pulsa Ctrl+C para parar.")
            if not os.environ.get("CDM_NO_BROWSER"):
                webbrowser.open(url)
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        say("Uno de los servidores se ha parado (mira el error de arriba).")
    except KeyboardInterrupt:
        pass
    finally:
        say("Parando...")
        stop(procs)


def wait_for_port(port: int, timeout: float = 60) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if port_in_use(port):
            return True
        time.sleep(0.3)
    return False


def projects_manager():
    """Gestor de `proyectos/` (solo biblioteca estándar: no necesita el entorno virtual)."""
    sys.path.insert(0, str(BACKEND))
    from core.errors import CoreError
    from core.projects import Projects
    return Projects(ROOT / "proyectos", ROOT / "data"), CoreError


def new_project(args: list[str]) -> None:
    import argparse
    parser = argparse.ArgumentParser(prog="run.py nuevo", description="Crea un proyecto nuevo.")
    parser.add_argument("nombre")
    parser.add_argument("--objetivo", default="", help="para qué sirve el proyecto")
    parser.add_argument("--llm", action="store_true", help="proyecto con modelo de lenguaje (Ollama)")
    a = parser.parse_args(args)
    manager, CoreError = projects_manager()
    try:
        info = manager.create(a.nombre, a.objetivo, "llm" if a.llm else "classic")
    except CoreError as exc:
        fail(f"No se pudo crear el proyecto: {exc.message}")
    say(f"Proyecto creado en {info['path']}")


def list_projects() -> None:
    manager, _ = projects_manager()
    for p in manager.list():
        kind = "modelo de lenguaje" if p["kind"] == "llm" else "ML clásico"
        print(f"  {p['slug']:<28} {kind:<20} {p['goal']}")


def main() -> None:
    if sys.version_info < (3, 10):
        fail("Hace falta Python 3.10 o superior.")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    if cmd == "start":
        start()
    elif cmd == "setup":
        setup_backend()
        setup_frontend()
        say("Dependencias instaladas.")
    elif cmd == "test":
        setup_backend()
        sys.exit(subprocess.run([str(VENV_PY), "-m", "pytest", *sys.argv[2:]], cwd=BACKEND).returncode)
    elif cmd == "setup-viz":
        setup_backend()
        say("Instalando PyTorch y transformers para «Ver por dentro» (unos 3 GB, solo una vez)...")
        req = BACKEND / "requirements-viz.txt"
        sys.exit(subprocess.run([str(VENV_PY), "-m", "pip", "install", "-r", str(req)]).returncode)
    elif cmd == "nuevo":
        new_project(sys.argv[2:])
    elif cmd == "proyectos":
        list_projects()
    else:
        fail(f"Comando desconocido: {cmd}. Usa: start | setup | test | nuevo | proyectos | setup-viz")


if __name__ == "__main__":
    main()

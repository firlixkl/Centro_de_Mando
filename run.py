#!/usr/bin/env python3
"""Lanzador del centro de mando. Un solo comando:

    python3 run.py          instala lo necesario (solo la 1.ª vez) y arranca todo
    python3 run.py test     ejecuta las pruebas automáticas del backend
    python3 run.py setup    solo instala dependencias
    python3 run.py nuevo "Nombre" [--llm] [--objetivo "..."]   crea un proyecto
    python3 run.py proyectos                                   lista los proyectos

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


def wait_for_port(port: int, timeout: float = 60) -> bool:
    import socket
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.3)
    return False


def start() -> None:
    setup_backend()
    setup_frontend()
    env = {**os.environ, "CDM_API_PORT": str(API_PORT)}
    procs = [
        subprocess.Popen(
            [str(VENV_PY), "-m", "uvicorn", "--factory", "api.main:create_app",
             "--host", "127.0.0.1", "--port", str(API_PORT), "--reload"],
            cwd=BACKEND, env=env,
        ),
        subprocess.Popen(
            [NPM, "run", "dev", "--", "--port", str(UI_PORT), "--strictPort"],
            cwd=FRONTEND, env=env,
        ),
    ]
    url = f"http://localhost:{UI_PORT}"
    if wait_for_port(UI_PORT):
        say(f"Listo: interfaz en {url}  ·  API en http://localhost:{API_PORT}/docs")
        say("Pulsa Ctrl+C para parar.")
        if not os.environ.get("CDM_NO_BROWSER"):
            webbrowser.open(url)
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        say("Parando...")
        for p in procs:
            if p.poll() is None:
                if IS_WINDOWS:
                    p.terminate()
                else:
                    p.send_signal(signal.SIGINT)
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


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
    elif cmd == "nuevo":
        new_project(sys.argv[2:])
    elif cmd == "proyectos":
        list_projects()
    else:
        fail(f"Comando desconocido: {cmd}. Usa: start | setup | test | nuevo | proyectos")


if __name__ == "__main__":
    main()

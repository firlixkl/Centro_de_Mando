"""Encender Ollama desde la interfaz.

Hay dos formas habituales de tener Ollama instalado:

- Como servicio del sistema (el instalador oficial de Linux crea `ollama.service`,
  que corre con el usuario `ollama` y guarda los modelos en /usr/share/ollama).
  Se enciende con `systemctl start ollama`. Si el sistema pide contraseña, se
  intenta con `pkexec`, que abre la ventana de contraseña del escritorio.
  OJO: lanzar aquí `ollama serve` a mano no sirve, porque correría con tu
  usuario y buscaría los modelos en ~/.ollama, donde no están.
- Sin servicio (macOS, Windows o instalación manual): se lanza `ollama serve`
  en segundo plano, como hace `run.py`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from ..errors import CoreError

UNIT = "ollama.service"
POLKIT_HINT = (
    "To start it without a password from now on, allow your user to start the service with a polkit "
    "rule (see the Centro de mando README, section Ollama)."
)

Runner = Callable[[list[str], float], subprocess.CompletedProcess]


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def has_systemd_unit(run: Runner = _run) -> bool:
    if shutil.which("systemctl") is None:
        return False
    try:
        return run(["systemctl", "cat", UNIT], 5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def start_ollama(is_up: Callable[[], bool], log_dir: Path, run: Runner = _run,
                 unit: bool | None = None, wait_s: float = 15) -> dict:
    """Enciende Ollama si está apagado. Devuelve cómo se ha encendido.

    Lanza CoreError con un mensaje claro si no se puede."""
    if is_up():
        return {"started": False, "method": "already_running"}
    unit = has_systemd_unit(run) if unit is None else unit
    if unit:
        method = "systemctl"
        res = run(["systemctl", "--no-ask-password", "start", UNIT], 20)
        if res.returncode != 0 and shutil.which("pkexec"):
            # Pide la contraseña con la ventana del escritorio (si hay una sesión gráfica).
            method = "pkexec"
            try:
                res = run(["pkexec", "systemctl", "start", UNIT], 120)
            except subprocess.TimeoutExpired as exc:
                raise CoreError("ollama_start_failed",
                                "Nobody typed the password in time. " + POLKIT_HINT, status=503) from exc
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip().splitlines()[-1:] or ["unknown error"]
            raise CoreError("ollama_start_failed",
                            f"Could not start {UNIT}: {detail[0]}. {POLKIT_HINT}", status=503)
    else:
        exe = shutil.which("ollama")
        if exe is None:
            raise CoreError("ollama_not_installed",
                            "Ollama is not installed: curl -fsSL https://ollama.com/install.sh | sh", status=503)
        method = "serve"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = open(log_dir / "ollama.log", "a")  # noqa: SIM115 - se queda abierto para el proceso hijo
        subprocess.Popen([exe, "serve"], stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                         start_new_session=os.name != "nt")
    end = time.time() + wait_s
    while time.time() < end:
        if is_up():
            return {"started": True, "method": method}
        time.sleep(0.5)
    raise CoreError("ollama_start_failed", f"Ollama was started ({method}) but is not answering yet", status=503)

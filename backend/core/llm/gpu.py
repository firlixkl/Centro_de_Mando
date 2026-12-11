"""Estado de la tarjeta gráfica con `nvidia-smi` (viene con el driver de NVIDIA).

VRAM es la memoria de la gráfica: el modelo tiene que caber en ella para
ir rápido. Si no hay gráfica NVIDIA se devuelve None y la app sigue funcionando.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable

QUERY = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"


def _run_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        return subprocess.run([exe, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None


def gpu_status(runner: Callable[[], str | None] = _run_smi) -> dict | None:
    """Primera GPU: nombre, VRAM usada y total (MiB), uso (%) y temperatura (°C)."""
    out = runner()
    if not out or not out.strip():
        return None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return None

    def num(v: str) -> float | None:
        try:
            return float(v)
        except ValueError:
            return None

    return {"name": parts[0], "vram_used_mb": num(parts[1]), "vram_total_mb": num(parts[2]),
            "utilization": num(parts[3]), "temperature": num(parts[4])}

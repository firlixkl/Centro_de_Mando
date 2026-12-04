"""Entrenamientos en segundo plano.

La interfaz lanza un trabajo, recibe su id y pregunta cada medio segundo
cómo va (progreso + puntos de la curva). Se ejecuta uno a la vez para no
saturar la CPU; los demás esperan en cola. Los trabajos viven en memoria:
si se reinicia el servidor se pierde el historial de trabajos, no los modelos.
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import training
from .errors import CoreError
from .workspace import Workspace

MAX_KEPT_JOBS = 50


@dataclass
class Job:
    id: str
    request: training.TrainRequest
    state: str = "queued"          # queued | running | done | failed | cancelled
    progress: float = 0.0
    history: list = field(default_factory=list)
    x_axis: str | None = None
    model_id: int | None = None
    error: dict | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id, "state": self.state, "progress": round(self.progress, 4),
            "points": list(self.history), "x_axis": self.x_axis, "model_id": self.model_id,
            "error": self.error, "created_at": self.created_at,
            "algorithm": self.request.algorithm, "task": self.request.task,
        }


class JobManager:
    def __init__(self, ws: Workspace, workers: int = 1):
        self.ws = ws
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="train")

    def start(self, req: training.TrainRequest) -> dict:
        job = Job(id=uuid.uuid4().hex[:12], request=req)
        with self._lock:
            self._jobs[job.id] = job
            self._trim()
        self._pool.submit(self._run, job)
        return job.to_dict()

    def get(self, job_id: str) -> dict:
        return self._job(job_id).to_dict()

    def list(self) -> list[dict]:
        with self._lock:
            return [j.to_dict() for j in reversed(self._jobs.values())]

    def cancel(self, job_id: str) -> dict:
        job = self._job(job_id)
        job.cancel_requested = True
        if job.state == "queued":
            job.state = "cancelled"
        return job.to_dict()

    def shutdown(self) -> None:
        for j in self._jobs.values():
            j.cancel_requested = True
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ #
    def _job(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise CoreError("job_not_found", f"Job {job_id} not found", status=404)
        return job

    def _trim(self) -> None:
        finished = [k for k, j in self._jobs.items() if j.state in ("done", "failed", "cancelled")]
        while len(self._jobs) > MAX_KEPT_JOBS and finished:
            self._jobs.pop(finished.pop(0))

    def _run(self, job: Job) -> None:
        if job.cancel_requested:
            job.state = "cancelled"
            return
        job.state = "running"

        def on_point(point: dict, progress: float, x_axis: str) -> None:
            job.x_axis = x_axis
            job.history.append(point)
            job.progress = min(progress, 0.99)

        try:
            model = training.train(self.ws, job.request, on_point=on_point,
                                   should_stop=lambda: job.cancel_requested)
            job.model_id = model["id"]
            job.progress = 1.0
            job.state = "done"
        except CoreError as exc:
            job.state = "cancelled" if exc.code == "cancelled" else "failed"
            job.error = {"code": exc.code, "message": exc.message}
        except Exception as exc:  # error inesperado: que se vea en la interfaz
            job.state = "failed"
            job.error = {"code": "unexpected", "message": repr(exc)}

"""Proyectos: cada objetivo (goles de la Real Sociedad, agente de pentesting...)
vive en su propia carpeta dentro de `proyectos/`, aislado de los demás.

    proyectos/<nombre>/
        proyecto.json      ficha: nombre, objetivo, tipo y fecha
        README.md          notas libres del proyecto
        config/            configuración (p. ej. llm.json para modelos de lenguaje)
        pruebas/           banco de preguntas para medir al modelo
        data/              base de datos, modelos y registros (no va a git)

El proyecto «general» es especial: es la carpeta `data/` de siempre, donde
están los datasets y modelos creados antes de que existieran los proyectos.

Este módulo solo usa la biblioteca estándar para que `run.py nuevo` funcione
sin el entorno virtual.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .errors import CoreError

GENERAL = "general"
KINDS = ("classic", "llm")
MANIFEST = "proyecto.json"

DEFAULT_LLM_CONFIG = {
    "model": "qwen3:1.7b",
    "system": "Eres un asistente útil. Responde en español de España.",
    "temperature": 0.7,
    "num_ctx": 4096,
    "think": False,
    "num_predict": 1024,
    "repeat_penalty": 1.1,
    "rag_enabled": False,
    "rag_top_k": 4,
    "rag_min_score": 0.45,
    "embed_model": "qwen3-embedding:0.6b",
    "rag_hybrid": True,
}

README = """# {name}

{goal}

- `proyecto.json`: ficha del proyecto.
- `config/`: configuración ({config_hint}).
- `pruebas/`: banco de preguntas para medir al modelo (un JSON por línea).
- `conocimiento/`: documentos (.md, .txt) que el modelo puede consultar con RAG.
- `data/`: base de datos, modelos y registros. No se sube a git.
"""


def slugify(name: str) -> str:
    """«Goles Real Sociedad» -> «goles-real-sociedad»."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Projects:
    """Gestor de la carpeta `proyectos/` y del proyecto «general»."""

    def __init__(self, root: str | Path, general_data: str | Path):
        self.root = Path(root)
        self.general_data = Path(general_data)

    # ------------------------------------------------------------- consulta
    def path(self, slug: str) -> Path:
        if slug == GENERAL:
            return self.general_data
        if slugify(slug) != slug or not slug:
            raise CoreError("project_not_found", f"Project {slug!r} not found", status=404)
        folder = self.root / slug
        if not (folder / MANIFEST).is_file():
            raise CoreError("project_not_found", f"Project {slug!r} not found", status=404)
        return folder

    def data_dir(self, slug: str) -> Path:
        """Carpeta de datos del proyecto (la que usa `Workspace`)."""
        return self.general_data if slug == GENERAL else self.path(slug) / "data"

    def get(self, slug: str) -> dict:
        if slug == GENERAL:
            return {"slug": GENERAL, "name": "General", "kind": "classic", "general": True,
                    "goal": "Datasets y modelos creados antes de existir los proyectos.",
                    "created_at": None, "path": str(self.general_data)}
        folder = self.path(slug)
        info = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        return {**info, "slug": slug, "general": False, "path": str(folder)}

    def list(self) -> list[dict]:
        found = []
        if self.root.is_dir():
            for folder in sorted(self.root.iterdir()):
                if (folder / MANIFEST).is_file():
                    found.append(self.get(folder.name))
        return [self.get(GENERAL), *found]

    # ------------------------------------------------------------- creación
    def create(self, name: str, goal: str = "", kind: str = "classic") -> dict:
        name = name.strip()
        slug = slugify(name)
        if not slug:
            raise CoreError("invalid_name", "The project needs a name")
        if kind not in KINDS:
            raise CoreError("invalid_kind", f"Kind must be one of {', '.join(KINDS)}")
        folder = self.root / slug
        if slug == GENERAL or folder.exists():
            raise CoreError("project_exists", f"Project {slug!r} already exists", status=409)

        subs = ("config", "pruebas", "data") + (("conocimiento",) if kind == "llm" else ())
        for sub in subs:
            (folder / sub).mkdir(parents=True)
        manifest = {"name": name, "goal": goal.strip(), "kind": kind, "created_at": _now()}
        (folder / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
        if kind == "llm":
            (folder / "config" / "llm.json").write_text(
                json.dumps(DEFAULT_LLM_CONFIG, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (folder / "pruebas" / "preguntas.jsonl").write_text(
                json.dumps({"id": "saludo", "question": "Preséntate en una frase.",
                            "expect": []}, ensure_ascii=False) + "\n", encoding="utf-8")
        hint = "llm.json: modelo, prompt de sistema y parámetros" if kind == "llm" else "libre"
        (folder / "README.md").write_text(
            README.format(name=name, goal=goal.strip() or "(sin objetivo todavía)", config_hint=hint),
            encoding="utf-8")
        return self.get(slug)

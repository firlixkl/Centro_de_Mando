"""Proyectos: crear, listar, aislar datos y elegir proyecto por cabecera."""

import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core import CoreError
from core.projects import Projects, slugify


def test_slugify():
    assert slugify("Goles Real Sociedad") == "goles-real-sociedad"
    assert slugify("  Agente de pentesting ¡v2!  ") == "agente-de-pentesting-v2"
    assert slugify("¿¿??") == ""


def test_create_and_list(tmp_path):
    p = Projects(tmp_path / "proyectos", tmp_path / "data")
    info = p.create("Agente de pentesting", "copiloto", kind="llm")
    folder = tmp_path / "proyectos" / "agente-de-pentesting"
    assert info["slug"] == "agente-de-pentesting" and info["kind"] == "llm"
    for sub in ("config/llm.json", "pruebas/preguntas.jsonl", "data", "README.md", "proyecto.json"):
        assert (folder / sub).exists(), sub
    assert json.loads((folder / "config/llm.json").read_text())["model"] == "qwen3:1.7b"

    p.create("Goles Real Sociedad")
    assert not (tmp_path / "proyectos/goles-real-sociedad/config/llm.json").exists()
    assert [x["slug"] for x in p.list()] == ["general", "agente-de-pentesting", "goles-real-sociedad"]


@pytest.mark.parametrize("name,kind,code", [
    ("", "classic", "invalid_name"), ("x", "raro", "invalid_kind"),
    ("General", "classic", "project_exists"),
])
def test_create_errors(tmp_path, name, kind, code):
    with pytest.raises(CoreError) as e:
        Projects(tmp_path / "p", tmp_path / "d").create(name, kind=kind)
    assert e.value.code == code


def test_unknown_and_unsafe_paths(tmp_path):
    p = Projects(tmp_path / "p", tmp_path / "d")
    for slug in ("nope", "../d", "a/b", ""):
        with pytest.raises(CoreError) as e:
            p.path(slug)
        assert e.value.code == "project_not_found"


def test_projects_are_isolated(tmp_path, csv_file):
    """Un dataset subido en un proyecto no aparece en otro ni en «general»."""
    client = TestClient(create_app(tmp_path / "data"))
    r = client.post("/api/projects", json={"name": "Goles", "goal": "predecir goles"})
    assert r.status_code == 200, r.text
    with open(csv_file, "rb") as fh:
        up = client.post("/api/datasets", files={"file": ("c.csv", fh)}, headers={"X-Project": "goles"})
    assert up.status_code == 200, up.text
    assert (tmp_path / "proyectos/goles/data/centro.db").exists()
    assert len(client.get("/api/datasets", headers={"X-Project": "goles"}).json()) == 1
    assert client.get("/api/datasets").json() == []
    assert client.get("/api/datasets?project=goles").json()[0]["n_rows"] == 120

    bad = client.get("/api/datasets", headers={"X-Project": "no-existe"})
    assert bad.status_code == 404 and bad.json()["code"] == "project_not_found"
    dup = client.post("/api/projects", json={"name": "goles"})
    assert dup.status_code == 409


def test_health_identifies_the_app(tmp_path):
    """El lanzador y la interfaz usan esto para no hablar con otro programa del mismo puerto."""
    h = TestClient(create_app(tmp_path / "data")).get("/api/health").json()
    assert h["ok"] and h["app"] == "centro-de-mando"

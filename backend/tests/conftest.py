"""Datos de prueba compartidos. Cada prueba usa una carpeta temporal limpia."""

import random

import pytest

from core import Workspace, datasets


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "data")


@pytest.fixture
def csv_file(tmp_path):
    """CSV pequeño con columna numérica, categórica, texto y dos objetivos."""
    rng = random.Random(0)
    lines = ["edad;ciudad;comentario;compra;gasto"]
    for i in range(120):
        edad = rng.randint(18, 70)
        ciudad = rng.choice(["Madrid", "Sevilla", "Bilbao"])
        compra = "si" if edad > 40 else "no"
        texto = "me encanta el producto" if compra == "si" else "no me convence nada"
        gasto = round(edad * 2.5 + rng.random(), 2)
        lines.append(f"{edad};{ciudad};{texto} {i};{compra};{gasto}")
    path = tmp_path / "clientes.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


@pytest.fixture
def dataset(ws, csv_file):
    return datasets.import_csv(ws, csv_file, "clientes")

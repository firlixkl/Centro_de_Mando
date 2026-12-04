"""Limpieza: duplicados, contradicciones, vacíos y tipos."""

import pytest

from core import CoreError, cleaning, datasets


@pytest.fixture
def dirty(ws, tmp_path):
    path = tmp_path / "sucio.csv"
    path.write_text(
        "texto,edad,etiqueta\n"
        "hola ,30,a\n"
        "hola,30,a\n"        # igual que la anterior tras quitar espacios
        "hola,30,a\n"        # duplicado exacto
        "adios,x40,b\n"      # edad mal escrita
        "adios,40,a\n"       # misma entrada que la siguiente, etiqueta distinta
        "adios,40,b\n"
        "adios,40,b\n"
        ",,\n"               # fila vacía
        "nada,,a\n",         # edad vacía
        encoding="utf-8")
    return datasets.import_csv(ws, path, "sucio")


def test_quality_report(ws, dirty):
    q = cleaning.quality(ws, dirty["id"], target="etiqueta")
    assert q["rows"] == 9 and q["exact_duplicates"] >= 2 and q["empty_rows"] == 1
    assert q["conflicting_rows"] == 3
    assert next(c for c in q["columns"] if c["name"] == "texto")["whitespace"] == 1


def test_clean_creates_new_dataset_and_keeps_original(ws, dirty):
    ops = {
        "trim_whitespace": True, "drop_empty_rows": True, "drop_exact_duplicates": True,
        "columns": {"edad": {"cast": "number", "fill": "value", "value": "40"}},
        "conflicts": {"target": "etiqueta", "action": "keep_majority"},
    }
    preview = cleaning.clean(ws, dirty["id"], ops, dry_run=True)
    assert "dataset" not in preview
    res = cleaning.clean(ws, dirty["id"], ops, dry_run=False)
    rows = datasets.load_frame(ws, res["dataset"]["id"]).to_dict("records")
    assert {(r["texto"], r["edad"], r["etiqueta"]) for r in rows} == {
        ("hola", 30, "a"), ("adios", 40, "b"), ("nada", 40, "a")}
    assert datasets.get_dataset(ws, dirty["id"])["n_rows"] == 9  # original intacto


def test_clean_rejects_bad_fill(ws, dirty):
    with pytest.raises(CoreError):
        cleaning.clean(ws, dirty["id"], {"columns": {"texto": {"fill": "mean"}}}, dry_run=True)

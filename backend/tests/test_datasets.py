from core import datasets


def test_import_detects_separator_and_columns(dataset):
    assert dataset["n_rows"] == 120
    assert dataset["columns"] == ["edad", "ciudad", "comentario", "compra", "gasto"]


def test_pagination_and_row_editing(ws, dataset):
    page = datasets.get_rows(ws, dataset["id"], offset=10, limit=5)
    assert len(page["rows"]) == 5 and page["total"] == 120

    rowid = page["rows"][0]["_rowid"]
    datasets.update_row(ws, dataset["id"], rowid, {"ciudad": "Valencia"})
    new_id = datasets.add_row(ws, dataset["id"], {"edad": "33", "ciudad": "Vigo"})
    datasets.delete_row(ws, dataset["id"], rowid)

    assert datasets.get_dataset(ws, dataset["id"])["n_rows"] == 120
    last = datasets.get_rows(ws, dataset["id"], offset=119, limit=1)["rows"][0]
    assert last["_rowid"] == new_id and last["edad"] == 33


def test_profile_infers_column_kinds(ws, dataset):
    kinds = {c["name"]: c["kind"] for c in datasets.profile(ws, dataset["id"])["columns"]}
    assert kinds == {"edad": "numeric", "ciudad": "categorical", "comentario": "text",
                     "compra": "categorical", "gasto": "numeric"}

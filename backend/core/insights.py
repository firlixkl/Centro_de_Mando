"""«Aprendizaje del modelo»: qué ha visto, cómo ha aprendido y por qué decide.

Se calcula una vez, justo después de entrenar, y se guarda con el modelo.
Todo sale de los datos reales, nada es inventado:

- data:      tamaño, equilibrio de clases, vacíos, duplicados y contradicciones.
- baseline:  lo que acertaría un modelo «tonto» (siempre la clase más común
             o siempre la media). Si el modelo no lo supera, no ha aprendido.
- fit:       acierto en entrenamiento frente a validación (sobreajuste).
- columns:   importancia de cada columna (permutation importance: cuánto
             empeora el modelo si esa columna se desordena al azar).
- drivers:   qué palabras, categorías o números empujan la decisión
             (coeficientes en modelos lineales, importancias en árboles).
- classes:   precisión y exhaustividad por clase y la confusión más común.
- errors:    los ejemplos de validación en los que más se equivoca.
- findings:  conclusiones en lenguaje claro (código + datos; la interfaz las traduce).

Si algo de esto falla, el entrenamiento no se pierde: se guarda el error.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import build_preprocessor

SAMPLE = 2_000          # filas de validación usadas para importancias
MAX_EXAMPLES = 8
TOP_TERMS = 10
LEAK_SCORE = 0.98       # una sola columna que acierta casi todo = sospechosa


def _cut(v: Any, n: int = 160) -> Any:
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "…"
    if isinstance(v, float):
        return None if np.isnan(v) else round(v, 4)
    return v


def _readable(name: str, features: dict[str, str]) -> dict:
    """'txt_comentario__roto' -> {column: comentario, kind: word, value: roto}."""
    prefix, _, rest = name.partition("__")
    if prefix == "num":
        return {"column": rest, "kind": "numeric", "value": None}
    if prefix == "cat":
        for col in sorted(features, key=len, reverse=True):
            if rest.startswith(col + "_"):
                value = rest[len(col) + 1:]
                return {"column": col, "kind": "category",
                        "value": None if value == "infrequent_sklearn" else value}
        return {"column": rest, "kind": "category", "value": None}
    if prefix.startswith("txt_"):
        return {"column": prefix[4:], "kind": "word", "value": rest}
    return {"column": name, "kind": "numeric", "value": None}


def _linear_coefs(est):
    model = getattr(est, "model", est)  # ScaledTargetSGD guarda el modelo dentro
    return getattr(model, "coef_", None)


# --------------------------------------------------------------------------- #
def _data_section(task, X, y, features, rows_loaded, rows_dropped) -> dict:
    n = len(X)
    out: dict[str, Any] = {
        "rows_loaded": int(rows_loaded), "rows_used": int(n),
        "rows_dropped_target": int(rows_dropped), "n_features": len(features),
        "missing": {c: round(float(X[c].isna().mean() if k == "numeric"
                                   else (X[c].isin(["", "__missing__"])).mean()), 4)
                    for c, k in features.items()},
        "constant": [c for c in features if X[c].nunique(dropna=False) <= 1],
        "id_like": [c for c, k in features.items()
                    if k != "text" and n > 50 and X[c].nunique() >= 0.95 * n
                    and k == "categorical"],
    }
    key = pd.util.hash_pandas_object(X, index=False)
    out["duplicate_rows"] = int(key.duplicated().sum())
    if task == "classification":
        counts = y.value_counts()
        out["classes"] = [{"class": str(c), "count": int(v), "share": round(v / n, 4)}
                          for c, v in counts.head(30).items()]
        frame = pd.DataFrame({"k": key.values, "y": y.values})
        per_key = frame.groupby("k")["y"].nunique()
        conflict_keys = per_key[per_key > 1].index
        out["conflicting_rows"] = int(frame["k"].isin(conflict_keys).sum())
    else:
        out["target"] = {k: round(float(v), 4) for k, v in
                         {"mean": y.mean(), "std": y.std(), "min": y.min(), "max": y.max()}.items()}
    text_cols = [c for c, k in features.items() if k == "text"]
    out["text"] = [{
        "column": c,
        "avg_words": round(float(X[c].str.split().str.len().mean()), 1),
        "empty_share": round(float((X[c].str.strip() == "").mean()), 4),
    } for c in text_cols]
    return out


def _leakage(task, features, X_tr, y_tr, X_te, y_te, seed) -> list[dict]:
    """Columnas que por sí solas aciertan casi todo (posible fuga de la respuesta)."""
    found = []
    for col, kind in list(features.items())[:30]:
        if kind == "text":
            continue  # en texto, que una columna lo explique todo es lo normal
        tree = (DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor)(
            max_depth=4, random_state=seed)
        pipe = Pipeline([("prep", build_preprocessor({col: kind})), ("m", tree)])
        idx = slice(0, 20_000)
        pipe.fit(X_tr[[col]].iloc[idx], np.asarray(y_tr)[idx])
        score = float(pipe.score(X_te[[col]], y_te))
        if score >= LEAK_SCORE:
            found.append({"column": col, "score": round(score, 4)})
    return found


def _drivers(task, est, prep, features, classes) -> dict | None:
    names = prep.get_feature_names_out()
    coefs = _linear_coefs(est)
    if coefs is not None:
        coefs = np.atleast_2d(np.asarray(coefs))
        groups = []
        if coefs.shape[0] == 1:
            row = coefs[0]
            order = np.argsort(row)
            groups.append({
                "class": classes[1] if classes is not None and len(classes) == 2 else None,
                "other": classes[0] if classes is not None and len(classes) == 2 else None,
                "positive": [{**_readable(names[i], features), "weight": round(float(row[i]), 4)}
                             for i in order[::-1][:TOP_TERMS] if row[i] > 0],
                "negative": [{**_readable(names[i], features), "weight": round(float(row[i]), 4)}
                             for i in order[:TOP_TERMS] if row[i] < 0],
            })
        else:
            for k, cls in enumerate(classes[:6]):
                row = coefs[k]
                order = np.argsort(row)[::-1][:TOP_TERMS]
                groups.append({"class": cls, "other": None, "negative": [],
                               "positive": [{**_readable(names[i], features),
                                             "weight": round(float(row[i]), 4)}
                                            for i in order if row[i] > 0]})
        return {"kind": "linear", "groups": groups}
    imp = getattr(est, "feature_importances_", None)
    if imp is not None:
        order = np.argsort(imp)[::-1][:TOP_TERMS * 2]
        return {"kind": "tree", "groups": [{
            "class": None, "other": None, "negative": [],
            "positive": [{**_readable(names[i], features), "weight": round(float(imp[i]), 4)}
                         for i in order if imp[i] > 0],
        }]}
    return None


def _errors(task, pipeline, X_te, y_te) -> list[dict]:
    y_true = np.asarray(y_te)
    pred = pipeline.predict(X_te)
    rows = []
    if task == "classification":
        pred = np.asarray([str(p) for p in pred])
        wrong = np.where(pred != y_true)[0]
        conf = np.zeros(len(wrong))
        if len(wrong) and hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X_te.iloc[wrong])
            conf = proba.max(axis=1)
        for j in np.argsort(-conf)[:MAX_EXAMPLES]:
            i = wrong[j]
            rows.append({"inputs": {c: _cut(v) for c, v in X_te.iloc[i].items()},
                         "actual": y_true[i], "predicted": pred[i],
                         "confidence": round(float(conf[j]), 4) if conf.any() else None})
    else:
        err = np.abs(pred - y_true.astype(float))
        for i in np.argsort(-err)[:MAX_EXAMPLES]:
            rows.append({"inputs": {c: _cut(v) for c, v in X_te.iloc[i].items()},
                         "actual": round(float(y_true[i]), 4), "predicted": round(float(pred[i]), 4),
                         "error": round(float(err[i]), 4)})
    return rows


def _findings(task, data, baseline, fit, leaks, columns) -> list[dict]:
    f: list[dict] = []
    n = data["rows_used"]
    if n < 200:
        f.append({"level": "warn", "code": "small_data", "params": {"n": n}})
    if data["rows_dropped_target"]:
        f.append({"level": "info", "code": "dropped_target",
                  "params": {"n": data["rows_dropped_target"]}})
    if task == "classification":
        shares = [c["share"] for c in data["classes"]]
        if max(shares) / max(min(shares), 1e-9) >= 4:
            minority = data["classes"][-1]
            f.append({"level": "warn", "code": "imbalance",
                      "params": {"cls": minority["class"], "pct": round(minority["share"] * 100, 1)}})
        if data["conflicting_rows"]:
            pct = round(data["conflicting_rows"] / n * 100, 1)
            f.append({"level": "bad" if pct >= 5 else "warn", "code": "conflicts",
                      "params": {"n": data["conflicting_rows"], "pct": pct}})
    if data["duplicate_rows"]:
        f.append({"level": "info", "code": "duplicates",
                  "params": {"n": data["duplicate_rows"],
                             "pct": round(data["duplicate_rows"] / n * 100, 1)}})
    for col, share in data["missing"].items():
        if share >= 0.2:
            f.append({"level": "warn", "code": "missing",
                      "params": {"column": col, "pct": round(share * 100, 1)}})
    for col in data["constant"]:
        f.append({"level": "warn", "code": "constant", "params": {"column": col}})
    for col in data["id_like"]:
        f.append({"level": "warn", "code": "id_like", "params": {"column": col}})
    for leak in leaks:
        f.append({"level": "bad", "code": "leakage",
                  "params": {"column": leak["column"], "pct": round(leak["score"] * 100, 1)}})
    gap = fit["train"] - fit["val"]
    if gap > 0.1:
        f.append({"level": "warn", "code": "overfitting",
                  "params": {"train": fit["train"], "val": fit["val"]}})
    if task == "classification":
        weak = fit["val"] - baseline["score"] < 0.02
    else:
        weak = fit["val"] < 0.05
    if weak:
        f.append({"level": "bad", "code": "no_better_than_baseline",
                  "params": {"val": fit["val"], "baseline": baseline["score"]}})
    if columns:
        total = sum(max(c["importance"], 0) for c in columns) or 1
        top = columns[0]
        share = max(top["importance"], 0) / total
        if share >= 0.7 and len(columns) > 1:
            f.append({"level": "info", "code": "dominant_column",
                      "params": {"column": top["column"], "pct": round(share * 100, 1)}})
    if not any(x["level"] in ("warn", "bad") for x in f):
        f.append({"level": "ok", "code": "looks_good",
                  "params": {"val": fit["val"], "baseline": baseline["score"]}})
    order = {"bad": 0, "warn": 1, "info": 2, "ok": 3}
    return sorted(f, key=lambda x: order[x["level"]])


# --------------------------------------------------------------------------- #
def compute(*, task, features, X, y, X_tr, y_tr, X_te, y_te, pipeline, rows_loaded,
            rows_dropped, seed) -> dict:
    try:
        est = pipeline.named_steps["model"]
        prep = pipeline.named_steps["prep"]
        classes = [str(c) for c in est.classes_] if task == "classification" else None

        data = _data_section(task, X, y, features, rows_loaded, rows_dropped)

        if task == "classification":
            share = float(pd.Series(np.asarray(y_te)).value_counts(normalize=True).iloc[0])
            baseline = {"score": round(share, 4),
                        "cls": str(pd.Series(np.asarray(y_tr)).value_counts().index[0])}
        else:
            mean = float(np.mean(np.asarray(y_tr, dtype=float)))
            baseline = {"score": 0.0, "mean": round(mean, 4),
                        "mae": round(float(np.mean(np.abs(np.asarray(y_te, dtype=float) - mean))), 4)}

        rng = np.random.default_rng(seed)
        tr_idx = rng.choice(len(X_tr), min(len(X_tr), SAMPLE * 5), replace=False)
        fit = {"train": round(float(pipeline.score(X_tr.iloc[tr_idx], np.asarray(y_tr)[tr_idx])), 4),
               "val": round(float(pipeline.score(X_te, y_te)), 4),
               "metric": "accuracy" if task == "classification" else "r2"}

        te_idx = rng.choice(len(X_te), min(len(X_te), SAMPLE), replace=False)
        perm = permutation_importance(pipeline, X_te.iloc[te_idx], np.asarray(y_te)[te_idx],
                                      n_repeats=3, random_state=seed)
        columns = sorted(
            [{"column": c, "importance": round(float(m), 4), "std": round(float(s), 4)}
             for c, m, s in zip(X_te.columns, perm.importances_mean, perm.importances_std)],
            key=lambda c: -c["importance"])

        per_class = None
        if task == "classification":
            y_pred = [str(p) for p in pipeline.predict(X_te)]
            rep = skm.classification_report(list(y_te), y_pred, output_dict=True, zero_division=0)
            per_class = [{"class": c, "precision": round(rep[c]["precision"], 4),
                          "recall": round(rep[c]["recall"], 4), "support": int(rep[c]["support"])}
                         for c in classes if c in rep][:30]

        leaks = _leakage(task, features, X_tr, y_tr, X_te, y_te, seed)
        return {
            "data": data, "baseline": baseline, "fit": fit, "columns": columns,
            "drivers": _drivers(task, est, prep, features, classes),
            "classes": per_class, "errors": _errors(task, pipeline, X_te, y_te),
            "leaks": leaks,
            "findings": _findings(task, data, baseline, fit, leaks, columns),
        }
    except Exception as exc:  # el análisis nunca debe tumbar el entrenamiento
        return {"error": repr(exc)}

"""Treino, seleção por validação e avaliação final."""
from __future__ import annotations

import json
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import ROOT
from src.data.pipeline import read_split
from src.evaluation.core import calculate, plot_confusion, plot_roc, save_result

PARAMS = {"naive_bayes": [0.1, 0.5, 1.0, 2.0], "svm": [0.1, 1.0, 10.0]}


def make_model(name: str, parameter: float) -> Pipeline:
    classifier = MultinomialNB(alpha=parameter) if name == "naive_bayes" else LinearSVC(C=parameter, random_state=42)
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)), ("model", classifier)])


def train() -> dict:
    training, validation = read_split("train"), read_split("validation")
    output = ROOT / "results/classical"
    output.mkdir(parents=True, exist_ok=True)
    selected = {}
    for name, parameters in PARAMS.items():
        best_score = -1.0
        for parameter in parameters:
            model = make_model(name, parameter)
            started = time.perf_counter()
            model.fit(training["text"], training["label"])
            duration = time.perf_counter() - started
            predictions = model.predict(validation["text"])
            score = f1_score(validation["label"], predictions, pos_label="positive")
            if score > best_score:
                best_score, best_model, best_parameter, best_duration = score, model, parameter, duration
        joblib.dump(best_model, output / f"{name}.joblib")
        selected[name] = {"parameter": best_parameter, "validation_f1": best_score, "train_seconds": best_duration}
    (output / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return selected


def evaluate() -> dict:
    test = read_split("test")
    output = ROOT / "results/classical"
    selection_path = output / "selection.json"
    if not selection_path.exists():
        raise FileNotFoundError("Modelos não treinados. Execute train-classical primeiro.")
    selected = json.loads(selection_path.read_text(encoding="utf-8"))
    results = {}
    for name in PARAMS:
        model = joblib.load(output / f"{name}.joblib")
        started = time.perf_counter()
        predictions = model.predict(test["text"]).tolist()
        if name == "naive_bayes":
            positive_index = list(model.classes_).index("positive")
            scores = model.predict_proba(test["text"])[:, positive_index].tolist()
        else:
            scores = model.decision_function(test["text"]).tolist()
        duration = time.perf_counter() - started
        metrics = calculate(test["label"].tolist(), predictions, scores)
        metrics.update({"model": name, "strategy": "tfidf", "test_ids": test["id"].tolist(), "inference_seconds": duration, "seconds_per_100": duration / len(test) * 100, "training": selected[name]})
        frame = pd.DataFrame({"id": test["id"], "true": test["label"], "predicted": predictions, "score": scores})
        save_result(output / f"{name}.json", metrics, frame)
        plot_confusion(metrics["confusion_matrix"], name, ROOT / f"results/figures/{name}_confusion.png")
        plot_roc(test["label"].tolist(), scores, name, ROOT / f"results/figures/{name}_roc.png")
        results[name] = metrics
    return results

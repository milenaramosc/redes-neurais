"""Métricas comuns aos modelos clássicos e à LLM."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

LABELS = ["negative", "positive"]


def calculate(y_true: list[str], y_pred: list[str | None], scores: list[float] | None = None) -> dict:
    """Conta saídas inválidas como erros; AUC requer scores válidos em toda a amostra."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Rótulos incompatíveis ou vazios")
    if any(label not in LABELS for label in y_true):
        raise ValueError("Classe real inválida")
    valid = [i for i, value in enumerate(y_pred) if value in LABELS]
    invalid = len(y_true) - len(valid)
    truth = [y_true[i] for i in valid]
    pred = [y_pred[i] for i in valid]
    result = {"n_total": len(y_true), "n_valid": len(valid), "n_invalid": invalid, "coverage": len(valid) / len(y_true), "accuracy": sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true), "precision": None, "recall": None, "f1": None, "macro_f1": None, "weighted_f1": None, "auc_roc": None, "confusion_matrix": None}
    if valid:
        result.update({"precision": float(precision_score(truth, pred, pos_label="positive", zero_division=0)), "recall": float(recall_score(truth, pred, pos_label="positive", zero_division=0)), "f1": float(f1_score(truth, pred, pos_label="positive", zero_division=0)), "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)), "weighted_f1": float(f1_score(truth, pred, average="weighted", zero_division=0)), "confusion_matrix": confusion_matrix(truth, pred, labels=LABELS).tolist()})
    if scores is not None and invalid == 0 and len(scores) == len(y_true) and len(set(y_true)) == 2 and all(np.isfinite(scores)):
        result["auc_roc"] = float(roc_auc_score([x == "positive" for x in y_true], scores))
    return result


def save_result(path: Path, result: dict, predictions: pd.DataFrame | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if predictions is not None:
        predictions.to_csv(path.with_suffix(".csv"), index=False)


def plot_confusion(matrix: list[list[int]], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", xticklabels=LABELS, yticklabels=LABELS, cmap="Blues", ax=ax)
    ax.set(xlabel="Previsto", ylabel="Real", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_roc(truth: list[str], scores: list[float], title: str, path: Path) -> None:
    fpr, tpr, _ = roc_curve([x == "positive" for x in truth], scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title=title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)

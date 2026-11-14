"""Tabela e gráficos comparativos somente com resultados completos."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import ROOT


def compare() -> pd.DataFrame:
    classical = ROOT / "results/classical"
    needed = [classical / f"{name}.json" for name in ("naive_bayes", "svm")]
    if not all(path.exists() for path in needed):
        raise FileNotFoundError("Execute train-classical e evaluate-classical primeiro")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in needed]
    reference_ids = results[0]["test_ids"]
    if results[1]["test_ids"] != reference_ids:
        raise ValueError("Os modelos clássicos não usam o mesmo teste")
    llm_root = ROOT / "results/llm/full"
    if llm_root.exists():
        latest = {}
        for path in llm_root.glob("*/**/metrics.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["test_ids"] == reference_ids:
                strategy = result["strategy"]
                if strategy not in latest or path.stat().st_mtime > latest[strategy][0]:
                    latest[strategy] = (path.stat().st_mtime, result)
        for strategy in ("zero-shot", "few-shot-3", "few-shot-5", "few-shot-10", "few-shot-20"):
            if strategy in latest:
                results.append(latest[strategy][1])
    columns = ["model", "strategy", "accuracy", "precision", "recall", "f1", "auc_roc", "seconds_per_100", "coverage", "n_total"]
    frame = pd.DataFrame([{key: result.get(key) for key in columns} for result in results])
    output = ROOT / "results/comparisons"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "comparison.csv", index=False)
    (output / "comparison.json").write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")
    zero = frame.loc[frame["strategy"] == "zero-shot"]
    if not zero.empty:
        def show(value: float | None) -> str:
            return "indisponível" if pd.isna(value) else f"{value:.4f}"

        baseline = zero.iloc[-1]
        lines = ["# Diferença entre zero-shot e few-shot", "", f"Zero-shot: acurácia {show(baseline['accuracy'])}, F1 {show(baseline['f1'])}, cobertura {show(baseline['coverage'])}.", ""]
        for shots in (3, 5, 10, 20):
            candidates = frame.loc[frame["strategy"] == f"few-shot-{shots}"]
            if candidates.empty:
                continue
            row = candidates.iloc[-1]
            delta = (row["accuracy"] - baseline["accuracy"]) * 100
            lines.append(f"- {shots} exemplos: acurácia {show(row['accuracy'])}, F1 {show(row['f1'])}, cobertura {show(row['coverage'])}; diferença de {delta:+.2f} pontos percentuais na acurácia.")
        lines.extend(["", "Diferenças são observações deste modelo, seed e seleção de exemplos; não estabelecem causalidade ou tendência geral. AUC-ROC da LLM permanece indisponível sem scores contínuos."])
        (output / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figures = ROOT / "results/figures"
    figures.mkdir(parents=True, exist_ok=True)
    frame["display"] = frame["model"] + " / " + frame["strategy"]
    for metric, title in (("accuracy", "Acurácia"), ("f1", "F1"), ("seconds_per_100", "Tempo por 100 amostras (s)")):
        fig, ax = plt.subplots(figsize=(max(7, len(frame) * 1.3), 4))
        sns.barplot(data=frame, x="display", y=metric, ax=ax)
        ax.set(xlabel="Modelo / estratégia", ylabel=title, title=title)
        ax.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        fig.savefig(figures / f"comparison_{metric}.png", dpi=180)
        plt.close(fig)
    return frame.drop(columns="display")

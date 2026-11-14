"""Seleção determinística e construção dos prompts."""
from __future__ import annotations

import json

import pandas as pd

from src.config import ROOT

SHOTS = (3, 5, 10, 20)


def select_examples(train: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    if count not in SHOTS:
        raise ValueError("Shots deve ser 3, 5, 10 ou 20")
    labels = ["negative", "positive"]
    allocations = {labels[0]: count // 2, labels[1]: count - count // 2}
    parts = []
    for label in labels:
        population = train.loc[train["label"] == label]
        if len(population) < allocations[label]:
            raise ValueError("Exemplos insuficientes na classe")
        parts.append(population.sample(n=allocations[label], random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_prompt(text: str, examples: pd.DataFrame | None = None) -> str:
    filename = "zero_shot.txt" if examples is None else "few_shot.txt"
    template = (ROOT / "prompts" / filename).read_text(encoding="utf-8")
    safe_text = json.dumps(text, ensure_ascii=False)
    rendered = ""
    if examples is not None:
        if len(examples) not in SHOTS:
            raise ValueError("Número de exemplos inválido")
        rendered = "\n".join(f"<review>{json.dumps(row.text, ensure_ascii=False)}</review>\nLabel: {row.label}" for row in examples.itertuples())
    return template.format(text=safe_text, examples=rendered)

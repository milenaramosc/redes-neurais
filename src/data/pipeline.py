"""Download, limpeza e divisão do corpus."""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import httpx
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT

FILES = ("amazon_cells_labelled.txt", "yelp_labelled.txt", "imdb_labelled.txt")


def download(config: dict) -> Path:
    """Preserva o arquivo bruto e registra sua origem e hash."""
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    data_format = config["dataset"]["format"]
    if data_format not in ("uci_zip", "csv"):
        raise ValueError("Formato não suportado; use uci_zip ou csv")
    destination = raw / ("dataset.zip" if data_format == "uci_zip" else "dataset.csv")
    if not destination.exists():
        response = httpx.get(config["dataset"]["url"], timeout=60, follow_redirects=True)
        response.raise_for_status()
        if data_format == "uci_zip" and not zipfile.is_zipfile(io.BytesIO(response.content)):
            raise ValueError("O arquivo recebido não é um ZIP válido")
        destination.write_bytes(response.content)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    (raw / "source.json").write_text(
        json.dumps({"url": config["dataset"]["url"], "sha256": digest}, indent=2),
        encoding="utf-8",
    )
    return destination


def normalize(text: str) -> str:
    """Remove apenas espaços redundantes; mantém pontuação e caixa semântica."""
    return re.sub(r"\s+", " ", text).strip()


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove registros inválidos e duplicatas textuais antes do split."""
    data = frame.copy()
    original = len(data)
    data["text"] = data["text"].map(lambda x: normalize(x) if isinstance(x, str) else "")
    invalid = (~data["label"].isin(["positive", "negative"])) | data["text"].eq("")
    invalid_count = int(invalid.sum())
    data = data.loc[~invalid].copy()
    data["text_key"] = data["text"].str.casefold()
    conflicts = data.groupby("text_key")["label"].nunique()
    conflicted = set(conflicts[conflicts > 1].index)
    conflict_count = int(data["text_key"].isin(conflicted).sum())
    data = data.loc[~data["text_key"].isin(conflicted)]
    duplicates = int(data.duplicated("text_key").sum())
    data = data.drop_duplicates("text_key").drop(columns="text_key").reset_index(drop=True)
    return data, {"original": original, "invalid": invalid_count, "conflicting_labels": conflict_count, "duplicates": duplicates, "retained": len(data)}


def load_raw(config: dict) -> pd.DataFrame:
    if config["dataset"]["format"] == "csv":
        dataset = config["dataset"]
        source = pd.read_csv(download(config))
        text_column = dataset.get("text_column", "text")
        label_column = dataset.get("label_column", "label")
        if text_column not in source or label_column not in source:
            raise ValueError("Colunas de texto ou rótulo ausentes no CSV")
        labels = source[label_column].map({0: "negative", 1: "positive", "0": "negative", "1": "positive", "negative": "negative", "positive": "positive"})
        return pd.DataFrame({"id": [f"csv:{i + 1}" for i in range(len(source))], "source": dataset["name"], "text": source[text_column], "label": labels})
    archive = download(config)
    rows = []
    with zipfile.ZipFile(archive) as zipped:
        for filename in FILES:
            matches = [name for name in zipped.namelist() if name.endswith("/" + filename) and not name.startswith("__MACOSX/")]
            if len(matches) != 1:
                raise ValueError(f"Arquivo ausente ou ambíguo: {filename}")
            pending = []
            for line_no, line in enumerate(zipped.read(matches[0]).decode("utf-8-sig").splitlines()):
                text, sep, label = line.rpartition("\t")
                if not sep:
                    pending.append(line)
                    continue
                if label not in ("0", "1"):
                    raise ValueError(f"Rótulo inválido em {filename}:{line_no + 1}")
                full_text = " ".join(pending + [text])
                pending.clear()
                rows.append({"id": f"{filename}:{line_no + 1}", "source": filename.split("_")[0], "text": full_text, "label": "positive" if label == "1" else "negative"})
            if pending:
                raise ValueError(f"Texto sem rótulo ao fim de {filename}")
    return pd.DataFrame(rows)


def split_data(frame: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Divisão 70/15/15 estratificada e sem textos sobrepostos."""
    train, remainder = train_test_split(frame, test_size=0.30, random_state=seed, stratify=frame["label"])
    validation, test = train_test_split(remainder, test_size=0.50, random_state=seed, stratify=remainder["label"])
    result = {"train": train.sort_values("id").reset_index(drop=True), "validation": validation.sort_values("id").reset_index(drop=True), "test": test.sort_values("id").reset_index(drop=True)}
    keys = [set(part["text"].str.casefold()) for part in result.values()]
    if any(keys[i] & keys[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Vazamento de textos entre divisões")
    return result


def prepare(config: dict) -> dict:
    raw = load_raw(config)
    data, cleaning = clean(raw)
    parts = split_data(data, config["seed"])
    processed = ROOT / "data/processed"
    splits = ROOT / "data/splits"
    processed.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)
    data.to_csv(processed / "clean.csv", index=False)
    for name, part in parts.items():
        part.to_csv(splits / f"{name}.csv", index=False)
        (splits / f"{name}_ids.json").write_text(json.dumps(part["id"].tolist(), indent=2), encoding="utf-8")
    summary = {"cleaning": cleaning, "classes": data["label"].value_counts().to_dict(), "sources": data["source"].value_counts().to_dict(), "text_length": data["text"].str.len().describe().to_dict(), "splits": {key: len(value) for key, value in parts.items()}, "examples": data[["text", "label", "source"]].head(3).to_dict("records"), "seed": config["seed"]}
    (processed / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def read_split(name: str) -> pd.DataFrame:
    path = ROOT / "data/splits" / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError("Dados não preparados. Execute prepare-data primeiro.")
    return pd.read_csv(path)

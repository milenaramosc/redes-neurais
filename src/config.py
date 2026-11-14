"""Configuração central da aplicação."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    config_path = path or ROOT / "config/settings.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["llm"]["url"] = os.getenv(
        "OLLAMA_URL" if config["llm"]["backend"] == "ollama" else "OPENAI_BASE_URL",
        "http://localhost:11434" if config["llm"]["backend"] == "ollama" else "",
    )
    return config

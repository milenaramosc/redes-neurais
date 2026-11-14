"""Verifica persistência incremental sem depender de servidor LLM."""
import json

import pandas as pd

from src.llm import experiments, prompting
from src.llm.client import Generation


class FakeClient:
    calls = 0

    def identity(self):
        return {"backend": "fake", "model": "deterministic"}

    def generate(self, prompt):
        self.calls += 1
        return Generation("positive", 10, 1)


def test_run_resumes_without_duplicate_requests(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "zero_shot.txt").write_text("<review>{text}</review>", encoding="utf-8")
    (prompts / "few_shot.txt").write_text("{examples}<review>{text}</review>", encoding="utf-8")
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    monkeypatch.setattr(prompting, "ROOT", tmp_path)
    monkeypatch.setattr(experiments, "plot_confusion", lambda *args: None)
    train = pd.DataFrame([{"id": f"train-{i}", "text": f"example {i}", "label": "positive" if i % 2 else "negative"} for i in range(40)])
    test = pd.DataFrame([{"id": f"test-{i}", "text": f"test {i}", "label": "positive" if i % 2 else "negative"} for i in range(4)])
    monkeypatch.setattr(experiments, "read_split", lambda name: train if name == "train" else test)
    config = {"seed": 42, "llm": {"backend": "ollama", "model": "fake", "url": "http://fake", "max_requests": 100, "retries": 0, "currency": "USD", "input_price_per_million": None, "output_price_per_million": None, "price_date": None}}
    client = FakeClient()
    first = experiments.run(config, "few-shot", 3, 2, "resume", client)
    second = experiments.run(config, "few-shot", 3, 2, "resume", client)
    assert client.calls == 2
    assert first["n_total"] == second["n_total"] == 2
    assert first["scope"] == "quick" and first["auc_roc"] is None
    manifests = list((tmp_path / "results/llm/quick").glob("*/few-shot-3/manifest.json"))
    assert len(manifests) == 1
    assert len(json.loads(manifests[0].read_text())["examples"]) == 3

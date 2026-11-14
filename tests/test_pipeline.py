import pandas as pd

from src.data import pipeline
from src.data.pipeline import clean, split_data
from src.evaluation.core import calculate
from src.llm.parsing import parse_label
from src.llm.prompting import build_prompt, select_examples


def test_clean_and_split():
    rows = [{"id": str(i), "source": "test", "text": f"Unique review {i}", "label": "positive" if i % 2 else "negative"} for i in range(100)]
    rows += [{"id": "duplicate", "source": "test", "text": "unique review 0", "label": "negative"}, {"id": "empty", "source": "test", "text": "  ", "label": "positive"}]
    frame, report = clean(pd.DataFrame(rows))
    assert report["invalid"] == 1 and report["duplicates"] == 1
    first, second = split_data(frame), split_data(frame)
    assert [len(first[key]) for key in ("train", "validation", "test")] == [70, 15, 15]
    assert all(first[key]["id"].tolist() == second[key]["id"].tolist() for key in first)
    assert not set(first["train"]["text"]) & set(first["test"]["text"])


def test_metrics_and_parsing():
    result = calculate(["positive", "negative", "positive", "negative"], ["positive", "negative", "negative", None], [0.9, 0.1, 0.2, 0.5])
    assert result["accuracy"] == 0.5 and result["coverage"] == 0.75
    assert result["auc_roc"] is None and result["n_invalid"] == 1
    assert parse_label("positive") == "positive"
    assert parse_label("Classe: negative") == "negative"
    assert parse_label("I think positive") is None


def test_few_shot_excludes_test():
    train = pd.DataFrame([{"id": f"train-{i}", "text": f"Text {i}", "label": "positive" if i % 2 else "negative"} for i in range(50)])
    for count in (3, 5, 10, 20):
        selected = select_examples(train, count, 42)
        assert len(selected) == count
        prompt = build_prompt("TEST_SECRET", selected)
        assert prompt.count("<review>") == count + 1
        assert "TEST_SECRET" in prompt
        assert "test-id" not in prompt
    assert build_prompt("Review").count("<review>") == 1


def test_configurable_csv_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    (raw / "dataset.csv").write_text("sentence,sentiment\nGreat,1\nAwful,0\n", encoding="utf-8")
    config = {"dataset": {"name": "custom", "format": "csv", "url": "https://example.test/data.csv", "text_column": "sentence", "label_column": "sentiment"}}
    result = pipeline.load_raw(config)
    assert result["label"].tolist() == ["positive", "negative"]
    assert result["text"].tolist() == ["Great", "Awful"]

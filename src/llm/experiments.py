"""Execução incremental e reprodutível dos cenários de prompting."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime

import pandas as pd

from src.config import ROOT
from src.data.pipeline import read_split
from src.evaluation.core import calculate, plot_confusion, save_result
from src.llm.client import LLMClient, make_client
from src.llm.parsing import parse_label
from src.llm.prompting import SHOTS, build_prompt, select_examples


def scenario_name(strategy: str, shots: int | None = None) -> str:
    if strategy == "zero-shot":
        return "zero-shot"
    if strategy == "few-shot" and shots in SHOTS:
        return f"few-shot-{shots}"
    raise ValueError("Estratégia inválida")


def run(config: dict, strategy: str, shots: int | None = None, limit: int | None = None, run_id: str | None = None, client: LLMClient | None = None) -> dict:
    name = scenario_name(strategy, shots)
    train, test = read_split("train"), read_split("test")
    if limit is not None:
        if limit < 1:
            raise ValueError("O limite deve ser positivo")
        test = test.head(limit).copy()
    examples = None if strategy == "zero-shot" else select_examples(train, shots, config["seed"])
    if examples is not None and set(examples["id"]) & set(test["id"]):
        raise ValueError("Exemplos de teste apareceram no prompt")
    llm_config = config["llm"]
    client = client or make_client(llm_config)
    identity = client.identity()
    manifest = {"scenario": name, "test_ids": test["id"].tolist(), "seed": config["seed"], "model": identity, "parameters": {key: value for key, value in llm_config.items() if key != "url"}, "examples": [] if examples is None else examples[["id", "label"]].to_dict("records"), "prompt_template": (ROOT / "prompts" / ("zero_shot.txt" if examples is None else "few_shot.txt")).read_text(encoding="utf-8")}
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()[:12]
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    scope = "quick" if limit is not None and limit < len(read_split("test")) else "full"
    folder = ROOT / "results/llm" / scope / f"{run_id}-{fingerprint}" / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run ID já usado com configuração diferente")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    records_path = folder / "responses.jsonl"
    records = {}
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            records[row["id"]] = row
    started = time.perf_counter()
    for row in test.itertuples():
        if row.id in records:
            continue
        if len(records) >= llm_config["max_requests"]:
            raise RuntimeError("Limite de requisições atingido")
        prompt = build_prompt(row.text, examples)
        request_start = time.perf_counter()
        try:
            answer = client.generate(prompt)
            record = {"id": row.id, "true": row.label, "predicted": parse_label(answer.text), "raw_response": answer.text, "input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens, "retries": answer.retries, "error": None}
        except (RuntimeError, ValueError, KeyError) as error:
            record = {"id": row.id, "true": row.label, "predicted": None, "raw_response": None, "input_tokens": None, "output_tokens": None, "retries": llm_config["retries"], "error": str(error)}
        record["seconds"] = time.perf_counter() - request_start
        with records_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        records[row.id] = record
    ordered = [records[row.id] for row in test.itertuples()]
    metrics = calculate([row["true"] for row in ordered], [row["predicted"] for row in ordered])
    billable_seconds = sum(row["seconds"] for row in ordered)
    input_tokens = sum(row["input_tokens"] for row in ordered if row["input_tokens"] is not None)
    output_tokens = sum(row["output_tokens"] for row in ordered if row["output_tokens"] is not None)
    counts_complete = all(row["input_tokens"] is not None and row["output_tokens"] is not None for row in ordered)
    prices_present = all(llm_config.get(key) is not None for key in ("input_price_per_million", "output_price_per_million", "price_date"))
    cost = ((input_tokens * llm_config["input_price_per_million"] + output_tokens * llm_config["output_price_per_million"]) / 1_000_000 / len(ordered) * 100) if llm_config["backend"] != "ollama" and counts_complete and prices_present else None
    metrics.update({"model": llm_config["model"], "strategy": name, "run_id": run_id, "scope": scope, "test_ids": test["id"].tolist(), "wall_seconds_this_invocation": time.perf_counter() - started, "inference_seconds": billable_seconds, "seconds_per_100": billable_seconds / len(ordered) * 100, "requests": len(ordered), "failures": sum(row["error"] is not None for row in ordered), "retries": sum(row["retries"] for row in ordered), "input_tokens": input_tokens if counts_complete else None, "output_tokens": output_tokens if counts_complete else None, "api_cost_per_100": cost, "currency": llm_config["currency"] if cost is not None else None, "auc_note": "Indisponível: rótulos textuais não são scores contínuos."})
    save_result(folder / "metrics.json", metrics, pd.DataFrame(ordered))
    if metrics["confusion_matrix"] is not None:
        plot_confusion(metrics["confusion_matrix"], name, ROOT / "results/figures" / f"{run_id}-{name}_confusion.png")
    return metrics

"""Interface de linha de comando para o fluxo experimental."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from src.classical.training import evaluate, train
from src.config import load_config
from src.data.pipeline import download, prepare
from src.evaluation.comparison import compare
from src.llm.experiments import run

logger = logging.getLogger(__name__)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Experimentos reproduzíveis de classificação de sentimentos")
    p.add_argument("--seed", type=int, default=None, help="Sobrescreve a seed do arquivo de configuração")
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in (("download-data", "Baixa e preserva a base UCI"), ("prepare-data", "Limpa e divide os dados"), ("train-classical", "Ajusta NB e SVM na validação"), ("evaluate-classical", "Avalia os modelos no teste"), ("compare", "Gera tabela e figuras comparativas"), ("run-all", "Executa o fluxo clássico e, opcionalmente, as LLMs")):
        commands.add_parser(name, help=help_text)
    llm = commands.add_parser("run-llm", help="Executa zero-shot, few-shot ou todos os cenários")
    llm.add_argument("--strategy", choices=["zero-shot", "few-shot", "all"], required=True)
    llm.add_argument("--shots", type=int, choices=[3, 5, 10, 20])
    llm.add_argument("--limit", type=int, help="Amostras de teste para execução rápida")
    llm.add_argument("--run-id", help="Identificador estável para continuar uma execução")
    all_command = commands.choices["run-all"]
    all_command.add_argument("--with-llm", action="store_true", help="Inclui as cinco estratégias LLM")
    all_command.add_argument("--limit", type=int, help="Limita somente a execução LLM")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = load_config()
        if args.seed is not None:
            config["seed"] = args.seed
        if args.command == "download-data":
            result = str(download(config))
        elif args.command == "prepare-data":
            result = prepare(config)
        elif args.command == "train-classical":
            result = train()
        elif args.command == "evaluate-classical":
            result = evaluate()
        elif args.command == "compare":
            result = json.loads(compare().to_json(orient="records"))
        elif args.command == "run-llm":
            if args.strategy == "few-shot" and args.shots is None:
                parser().error("--shots é obrigatório para few-shot")
            if args.strategy != "few-shot" and args.shots is not None:
                parser().error("--shots só é válido para few-shot")
            scenarios = [("zero-shot", None)] + [("few-shot", count) for count in (3, 5, 10, 20)] if args.strategy == "all" else [(args.strategy, args.shots)]
            result = [run(config, strategy, shots, args.limit, args.run_id) for strategy, shots in scenarios]
        else:
            download(config)
            prepare(config)
            train()
            evaluate()
            result = {"classical": "concluído"}
            if args.with_llm:
                result["llm"] = [run(config, strategy, shots, args.limit) for strategy, shots in [("zero-shot", None), ("few-shot", 3), ("few-shot", 5), ("few-shot", 10), ("few-shot", 20)]]
            result["comparison"] = json.loads(compare().to_json(orient="records"))
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())

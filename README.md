# Classificação de sentimentos com modelos clássicos e LLM

Projeto acadêmico de classificação binária (`positive`/`negative`) de avaliações em inglês. Compara TF-IDF + Multinomial Naive Bayes, TF-IDF + SVM linear e cinco estratégias de prompting de uma LLM sobre **o mesmo teste**. A classe positiva em todas as métricas é `positive`.

## Dados e método

Fonte padrão: [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentencese), 3.000 sentenças (1.000 de Amazon, Yelp e IMDb), 1.500 positivas e 1.500 negativas, licença CC BY 4.0. O download original fica em `data/raw/dataset.zip`, acompanhado do URL e SHA-256. A limpeza elimina textos vazios, classes inválidas, duplicatas textuais e casos em que o mesmo texto tem rótulos conflitantes. Os splits estratificados 70/15/15 usam seed 42. A vetorização pertence ao `Pipeline` ajustado apenas no treino. O arquivo `data/processed/summary.json` registra quantidades reais, distribuição, comprimentos e três exemplos reais após o download.

## Pré-requisitos no Windows 10/11

Instale WSL 2 (`wsl --install` em PowerShell administrativo), Docker Desktop com backend WSL 2 e VS Code com extensões Docker, Python e Dev Containers. Abra esta pasta no VS Code. Docker Desktop deve estar em execução. A CPU basta para os modelos clássicos; para LLM local, escolha um modelo que caiba na memória disponível. O projeto também abre como Dev Container.

## Execução

No terminal do VS Code (PowerShell):

```powershell
Copy-Item .env.example .env
docker compose build
docker compose up -d ml
docker compose exec ml python -m src.cli --help
docker compose exec ml python -m src.cli download-data
docker compose exec ml python -m src.cli prepare-data
docker compose exec ml python -m src.cli train-classical
docker compose exec ml python -m src.cli evaluate-classical
docker compose exec ml python -m src.cli compare
docker compose exec ml pytest
```

JupyterLab: `http://localhost:8888`. Obtenha a URL com token gerado pelo servidor usando `docker compose exec ml jupyter server list`. Os resultados ficam em `results/classical`, `results/llm`, `results/comparisons` e `results/figures`; dados e modelos permanecem no diretório montado do projeto. `docker compose down` encerra os serviços sem apagar os arquivos.

Para iniciar Ollama opcionalmente:

```powershell
docker compose --profile llm up -d
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ml python -m src.cli run-llm --strategy zero-shot --limit 10 --run-id teste
docker compose exec ml python -m src.cli run-llm --strategy few-shot --shots 5 --limit 10 --run-id teste
docker compose exec ml python -m src.cli run-llm --strategy all --run-id final
docker compose exec ml python -m src.cli compare
```

O Ollama não é iniciado nem baixa modelos durante o build. A configuração padrão está em `config/settings.yaml`; altere `llm.model` para o nome exato do modelo obtido. Para outra API, defina `llm.backend: openai_compatible`, `OPENAI_BASE_URL` (terminando em `/v1`) e `OPENAI_API_KEY` em `.env`. Tarifas opcionais são por milhão de tokens e exigem data de referência; sem contagens reais a estimativa fica indisponível. Custo direto da API local Ollama não se aplica. Para GPU NVIDIA configurada no Docker Desktop/WSL 2, inicie com `docker compose -f compose.yaml -f compose.gpu.yaml --profile llm up -d`; sem o arquivo adicional, Ollama usa CPU.

As respostas são gravadas após cada amostra em `responses.jsonl`. Repetir o mesmo `--run-id`, configuração e escopo continua o trabalho sem repetir chamadas. Execuções limitadas ficam em `results/llm/quick`, separadas das completas. Um resultado LLM só entra na comparação se cobrir os mesmos IDs de teste dos modelos clássicos. O comando `run-all` executa a parte clássica; `run-all --with-llm` inclui a LLM. Para mudar a base, configure `dataset.format: csv`, `dataset.url`, `dataset.name`, `dataset.text_column` e `dataset.label_column` no YAML; os rótulos aceitos são `positive`/`negative` ou 1/0. Os experimentos consomem sempre os CSVs preparados.

## Problemas comuns

- `LLM indisponível`: inicie o perfil `llm`, confira `ollama list` e o nome do modelo.
- `Dados não preparados`: execute `prepare-data` antes de treinar ou chamar a LLM.
- Porta 8888 ocupada: altere o mapeamento em `compose.yaml`.
- Primeira execução lenta: o build instala bibliotecas, e a inferência local em CPU pode ser demorada.

Consulte [metodologia](docs/metodologia.md), [modelo de relatório](docs/relatorio_tecnico.md) e [roteiro de apresentação](docs/apresentacao_roteiro.md).

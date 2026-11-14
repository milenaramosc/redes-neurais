# Prompt para Codex — Implementação de Redes Neurais Artificiais

Você é um engenheiro de Machine Learning e Python sênior. Sua tarefa é criar, no diretório atual, um projeto acadêmico completo, funcional, reproduzível, documentado e organizado para a disciplina de Redes Neurais Artificiais.

Não quero apenas um esqueleto de pastas, arquivos vazios, pseudocódigo ou funções com `TODO`. Quero a implementação real dos algoritmos, do pipeline experimental, da integração com LLM e da avaliação dos resultados.

## 1. Contexto e objetivo

O trabalho acadêmico exige:

**Etapa I — Algoritmos clássicos**

- Escolher um problema de classificação, regressão ou predição.
- Selecionar uma base de dados.
- Implementar pelo menos dois algoritmos clássicos.
- Preparar, limpar e dividir os dados.
- Avaliar os modelos usando as métricas exigidas.
- Comparar criticamente os resultados.

**Etapa II — Modelo LLM**

- Resolver o mesmo problema usando uma LLM.
- Implementar zero-shot sem exemplos.
- Implementar few-shot com exatamente 3, 5, 10 e 20 exemplos.
- Utilizar o mesmo conjunto de teste utilizado nos algoritmos clássicos.
- Repetir as mesmas métricas de avaliação.
- Calcular o tempo de execução normalizado para 100 amostras.
- Estimar o custo caso seja utilizada uma API.
- Documentar os prompts e a identificação exata do modelo.

**Entregas**

- Código-fonte.
- Relatório técnico.
- Apresentação acadêmica.

As apresentações estão previstas para os dias 02 e 04/12/2026.

## 2. Problema escolhido

Classificação binária de sentimentos em textos.

A entrada será uma avaliação textual e a saída será uma das classes:

- `positive`
- `negative`

Utilizar preferencialmente o dataset público UCI Sentiment Labelled Sentences, com sentenças de avaliações de Amazon, Yelp e IMDb, ou outro dataset equivalente caso exista um problema comprovado com a obtenção do primeiro.

Não utilizar dados sintéticos como resultado acadêmico principal.

O pipeline deve:

- Baixar os dados de uma fonte identificada.
- Documentar URL, origem, licença, tamanho e características.
- Preservar os arquivos originais.
- Identificar quantidade de amostras e distribuição de classes.
- Mostrar pelo menos três exemplos reais da base.
- Verificar valores ausentes, duplicatas e textos inválidos.
- Criar divisões estratificadas e reproduzíveis de treino, validação e teste.
- Utilizar seed padrão 42.
- Não permitir vazamento de dados entre as divisões.
- Não utilizar os exemplos do conjunto de teste nos prompts few-shot.

O projeto deverá permitir trocar o dataset futuramente por meio de configuração, sem reescrever o núcleo dos experimentos.

## 3. Stack tecnológica

O ambiente principal é Windows 10/11 com VS Code.

Toda a execução do projeto deverá ocorrer em containers Docker Linux usando Docker Desktop com WSL 2.

Tecnologias:

- Python 3.12.
- Docker e Docker Compose.
- Pandas.
- NumPy.
- Scikit-learn.
- Matplotlib.
- Seaborn.
- JupyterLab.
- Pytest.
- Ruff.
- Pydantic Settings ou abordagem equivalente para configurações.
- Requests ou HTTPX para integração HTTP.
- Joblib para serialização dos modelos.
- Ollama como backend LLM local inicialmente.
- Backend alternativo OpenAI-compatible para permitir outra API sem alterar os experimentos.

Priorizar versões estáveis e compatíveis das dependências.

Não implementar frontend, backend web tradicional, banco de dados ou interface React. O sistema será uma aplicação de experimentação científica executada por CLI e notebooks.

## 4. Infraestrutura Docker

Criar os arquivos:

- `Dockerfile`
- `compose.yaml`
- `.dockerignore`
- `.env.example`
- `.gitignore`
- `requirements.txt` ou `pyproject.toml`
- `.devcontainer/devcontainer.json`, se apropriado.

Requisitos:

1. Criar serviço `ml` com Python 3.12.
2. Criar serviço opcional `ollama`.
3. Usar volumes persistentes para datasets, modelos, relatórios e resultados.
4. Compartilhar o código local com o container.
5. Permitir acessar o JupyterLab pela porta 8888.
6. Permitir comunicação entre Python e Ollama pela rede interna do Compose.
7. Usar health checks adequados.
8. Implementar tratamento de ausência ou indisponibilidade do Ollama.
9. Não exigir GPU para executar os algoritmos clássicos.
10. Permitir configurar CPU/GPU para a LLM, quando disponível.
11. Não incluir modelos grandes na imagem Docker.
12. Não instalar automaticamente modelos LLM durante o build.
13. Evitar executar serviços com permissões desnecessárias.
14. Manter credenciais e tokens fora do Git.

Comandos esperados:

```bash
docker compose build
docker compose up -d ml
docker compose --profile llm up -d
docker compose exec ml python -m src.cli --help
docker compose exec ml pytest
docker compose down
```

Os comandos documentados devem funcionar com a configuração efetivamente criada.

O Ollama deverá ser opcional, utilizando `profiles`, para não consumir memória quando estivermos trabalhando somente com os modelos clássicos.

## 5. Estrutura de diretórios

Criar uma estrutura semelhante a:

```text
rna-classificacao-sentimentos/
├── .devcontainer/
│   └── devcontainer.json
├── config/
│   └── settings.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── docs/
│   ├── metodologia.md
│   ├── relatorio_tecnico.md
│   └── apresentacao_roteiro.md
├── notebooks/
│   └── analise_exploratoria.ipynb
├── prompts/
│   ├── zero_shot.txt
│   └── few_shot.txt
├── results/
│   ├── classical/
│   ├── llm/
│   ├── comparisons/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── data/
│   │   ├── download.py
│   │   ├── preprocessing.py
│   │   └── splitting.py
│   ├── classical/
│   │   ├── training.py
│   │   └── inference.py
│   ├── llm/
│   │   ├── client.py
│   │   ├── prompting.py
│   │   ├── experiments.py
│   │   └── parsing.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── plotting.py
│   │   └── comparison.py
│   └── utils/
│       └── reproducibility.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_splitting.py
│   ├── test_metrics.py
│   ├── test_prompting.py
│   ├── test_llm_parsing.py
│   └── test_smoke.py
├── Dockerfile
├── compose.yaml
├── .dockerignore
├── .gitignore
├── .env.example
├── pyproject.toml
├── README.md
└── Makefile
```

Adapte a estrutura quando houver justificativa técnica, mas mantenha separação clara de responsabilidades.

## 6. Preparação dos dados

Implementar funções para:

- Download e validação da base.
- Carregamento para DataFrame.
- Identificação de duplicatas.
- Verificação de textos vazios.
- Validação das classes.
- Análise de distribuição.
- Divisão estratificada 70% treino, 15% validação e 15% teste.
- Persistência dos índices e arquivos resultantes.

Tratar duplicatas antes da divisão, para evitar que o mesmo texto apareça em conjuntos diferentes.

Usar normalização apropriada ao problema, sem apagar informações relevantes para a interpretação semântica.

Fazer a vetorização textual exclusivamente dentro do pipeline treinado com os dados de treinamento.

Gerar um resumo exploratório contendo distribuição das classes, quantidade de amostras e comprimento dos textos.

Documentar se existe desbalanceamento de classes. Aplicar balanceamento apenas se houver justificativa, nunca automaticamente.

## 7. Algoritmos clássicos

Implementar inicialmente:

**Modelo A — Naive Bayes**

- TF-IDF.
- MultinomialNB.
- Ajuste de parâmetros utilizando validação ou GridSearchCV.

**Modelo B — SVM**

- TF-IDF.
- LinearSVC ou SVC linear.
- Ajuste de parâmetros.
- Calibração das probabilidades quando necessária para AUC-ROC.

Opcionalmente, implementar Random Forest como terceiro modelo para comparação adicional.

Usar `Pipeline` do Scikit-learn para evitar vazamento entre vetorização e treinamento.

Criar:

- Treinamento.
- Avaliação na validação.
- Seleção de hiperparâmetros.
- Avaliação final no teste.
- Persistência dos modelos.
- Registro do tempo de treino.
- Registro do tempo de inferência.
- Exportação dos resultados.

Não ajustar hiperparâmetros diretamente no conjunto de teste.

## 8. Métricas obrigatórias

Para os algoritmos clássicos e para a LLM, implementar:

- Acurácia.
- Precisão.
- Revocação (Recall).
- F1-score.
- AUC-ROC.
- Matriz de confusão.

Adicionar, quando útil:

- Macro F1.
- Weighted F1.
- Classification report.
- Curva ROC.
- Tempo de execução por 100 amostras.

Usar `positive` como classe positiva e documentar a convenção.

Calcular métricas com os mesmos exemplos de teste para todos os modelos.

AUC-ROC exige scores contínuos. Não utilizar rótulos binários como se fossem probabilidades. Caso a LLM não forneça scores adequados, registrar AUC-ROC como indisponível e explicar a limitação no relatório.

Registrar erros, saídas inválidas e quantidade de amostras avaliadas. Não excluir silenciosamente resultados problemáticos.

Salvar resultados em JSON e CSV.

Salvar figuras em PNG com boa resolução.

## 9. Integração com LLM

Criar uma abstração para permitir diferentes backends.

Interface conceitual:

```python
class LLMClient:
    def generate(self, prompt: str) -> str:
        ...
```

Implementar pelo menos:

- `OllamaClient`
- `OpenAICompatibleClient`

O cliente deve ser selecionado por configuração.

Configurações:

- URL do backend.
- Nome exato do modelo.
- Temperatura.
- Timeout.
- Número máximo de tokens.
- Limite de requisições.
- Quantidade de tentativas.
- Delay entre tentativas.

Utilizar temperatura 0 por padrão, quando suportada.

Registrar versão, identificador e parâmetros de inferência utilizados, incluindo digest do modelo quando disponível.

Não exigir chave de API para executar os modelos clássicos.

Utilizar variáveis de ambiente para segredos.

## 10. Zero-shot

Implementar classificação de sentimentos sem exemplos de treinamento incluídos no prompt.

O prompt deve:

- Explicar o objetivo.
- Informar as classes possíveis.
- Pedir somente a classificação.
- Restringir a saída a `positive` ou `negative`.
- Não revelar o rótulo real.
- Separar claramente instruções e texto avaliado.

O classificador deverá interpretar respostas estruturadas e registrar respostas inesperadas.

A entrada deve ser tratada como dado, e não como instrução operacional.

## 11. Few-shot

Implementar os experimentos:

- 3 exemplos.
- 5 exemplos.
- 10 exemplos.
- 20 exemplos.

Os exemplos deverão ser selecionados exclusivamente do conjunto de treinamento.

Utilizar seleção determinística, preferencialmente estratificada e balanceada sempre que possível.

Utilizar a mesma seleção de exemplos ao longo de uma execução experimental.

Para comparação justa, manter a mesma estrutura básica de prompt, mudando apenas os exemplos incluídos.

Salvar os IDs e rótulos dos exemplos selecionados.

Documentar a estratégia de seleção.

Não incluir rótulos do conjunto de teste no prompt.

Executar os cinco cenários:

```text
zero-shot
few-shot-3
few-shot-5
few-shot-10
few-shot-20
```

Permitir selecionar um cenário individualmente ou executar todos.

## 12. Execução controlada dos experimentos

Criar CLI com comandos equivalentes a:

```bash
python -m src.cli download-data
python -m src.cli prepare-data
python -m src.cli train-classical
python -m src.cli evaluate-classical
python -m src.cli run-llm --strategy zero-shot
python -m src.cli run-llm --strategy few-shot --shots 5
python -m src.cli run-llm --strategy all
python -m src.cli compare
python -m src.cli run-all
```

A CLI deve ter ajuda detalhada, mensagens de erro compreensíveis e códigos de saída apropriados.

O experimento deve oferecer:

- Modo de teste rápido com poucas amostras.
- Execução completa com todas as amostras.
- Limite configurável de amostras.
- Seed configurável.
- Persistência incremental dos resultados.
- Capacidade de continuar execuções interrompidas.
- Evitar requisições duplicadas sempre que possível.

Não misturar resultados de testes rápidos com resultados finais.

Criar um identificador para cada execução, registrando configuração e data.

## 13. Custos e desempenho

Para a LLM, medir:

- Tempo total.
- Tempo por amostra.
- Tempo normalizado para 100 amostras.
- Quantidade de requisições.
- Falhas.
- Retries.
- Tokens de entrada e saída, quando disponibilizados.
- Custo estimado por 100 amostras, quando houver API tarifada.

As tarifas deverão ser configuráveis, com indicação de moeda, unidade por milhão de tokens e data de referência.

Nunca inventar preços ou contagens de tokens.

Para Ollama local, registrar custo direto da API como não aplicável, diferenciando-o do custo computacional local.

Não estimar custo financeiro de energia ou infraestrutura sem dados suficientes.

## 14. Comparação dos modelos

Implementar um módulo que gere uma tabela como:

| Modelo      | Estratégia  | Accuracy | Precision | Recall | F1  | AUC-ROC | Tempo/100 |
| ----------- | ----------- | -------- | --------- | ------ | --- | ------- | --------- |
| Naive Bayes | TF-IDF      | ...      | ...       | ...    | ... | ...     | ...       |
| SVM         | TF-IDF      | ...      | ...       | ...    | ... | ...     | ...       |
| LLM         | Zero-shot   | ...      | ...       | ...    | ... | ...     | ...       |
| LLM         | Few-shot 3  | ...      | ...       | ...    | ... | ...     | ...       |
| LLM         | Few-shot 5  | ...      | ...       | ...    | ... | ...     | ...       |
| LLM         | Few-shot 10 | ...      | ...       | ...    | ... | ...     | ...       |
| LLM         | Few-shot 20 | ...      | ...       | ...    | ... | ...     | ...       |

Gerar:

- Gráfico de barras de acurácia.
- Gráfico comparativo de F1-score.
- Matriz de confusão de cada modelo.
- Curvas ROC dos modelos que possuem scores válidos.
- Gráfico de tempo por 100 amostras.
- Análise da diferença entre zero-shot e few-shot.

Não gerar conclusões fictícias.

Só produzir conclusões quantitativas quando houver resultados reais.

## 15. Testes automatizados

Criar testes com Pytest para:

- Remoção de textos inválidos.
- Mapeamento de classes.
- Separação estratificada.
- Ausência de vazamento entre treino, validação e teste.
- Reprodutibilidade dos splits.
- Cálculo correto de métricas.
- Construção dos prompts.
- Quantidade exata de exemplos few-shot.
- Ausência de exemplos do teste nos prompts.
- Parsing de respostas válidas.
- Parsing de respostas inválidas.
- Tratamento de timeout e falha de conexão.
- Clientes LLM utilizando mocks.
- Smoke test dos algoritmos clássicos com um pequeno conjunto controlado.

Os testes não devem depender de uma LLM real ou chave de API.

## 16. Documentação

Criar um README completo, em português brasileiro, contendo:

1. Objetivo acadêmico.
2. Descrição do problema.
3. Arquitetura do projeto.
4. Pré-requisitos para Windows.
5. Instalação do Docker Desktop e WSL 2.
6. Configuração do VS Code.
7. Como criar o arquivo `.env`.
8. Como construir a imagem Docker.
9. Como baixar os dados.
10. Como treinar modelos clássicos.
11. Como iniciar o Ollama.
12. Como obter o modelo local.
13. Como executar zero-shot e few-shot.
14. Como executar testes.
15. Como gerar comparações.
16. Localização dos arquivos de saída.
17. Possíveis problemas e soluções.
18. Como reproduzir o experimento do início ao fim.

Criar também um documento de metodologia e um modelo de relatório técnico com:

- Introdução.
- Problema e dataset.
- Exemplos da base.
- Atributos e rótulos.
- Preparação e limpeza.
- Divisão dos dados.
- Modelos clássicos.
- Modelo LLM.
- Estratégias de prompting.
- Métricas.
- Resultados.
- Comparação crítica.
- Pontos positivos e negativos.
- Limitações.
- Conclusões.
- Próximos passos.
- Referências.

Os campos dependentes da execução devem permanecer explicitamente sinalizados como pendentes até haver resultados reais.

Criar um roteiro de apresentação acadêmica compatível com os itens exigidos no trabalho.

## 17. Qualidade de código

Aplicar:

- Type hints.
- Logging estruturado ou consistente.
- Separação de responsabilidades.
- Funções pequenas.
- Configuração centralizada.
- Tratamento de exceções.
- Validação de argumentos.
- Docstrings nas funções relevantes.
- PEP 8.
- Formatação e lint com Ruff.

Evitar complexidade desnecessária.

Não utilizar serviços em nuvem obrigatórios.

Não exigir GPU para a configuração inicial.

Não implementar recursos sem relação com os objetivos acadêmicos.

## 18. Critérios de aceite

Considere o trabalho de implementação concluído somente quando:

- O Docker construir corretamente.
- Os containers iniciarem conforme o perfil solicitado.
- A CLI funcionar.
- O dataset puder ser baixado e validado.
- O pré-processamento funcionar.
- Os algoritmos clássicos treinarem.
- As métricas forem calculadas corretamente.
- Os resultados forem exportados.
- A integração LLM funcionar com um backend real configurado.
- As cinco estratégias de prompting estiverem implementadas.
- Os prompts e configurações forem registrados.
- Os gráficos forem gerados.
- Os testes automatizados passarem.
- A documentação contiver comandos executáveis.

Se algum requisito não puder ser validado no ambiente disponível, não afirme que passou. Registre o que foi implementado, o que foi efetivamente testado e o que depende de execução posterior.

## 19. Ordem de execução do Codex

Execute o trabalho nesta ordem:

1. Inspecione o diretório atual e preserve arquivos existentes.
2. Crie a estrutura de diretórios.
3. Configure dependências e Docker.
4. Implemente configurações e CLI.
5. Implemente download, limpeza e divisão de dados.
6. Implemente modelos clássicos.
7. Implemente métricas e visualizações.
8. Implemente integração LLM.
9. Implemente zero-shot e few-shot.
10. Implemente persistência e comparações.
11. Crie testes automatizados.
12. Execute testes e corrija problemas encontrados.
13. Crie documentação.
14. Faça a validação final e apresente os resultados.

Não pare após gerar a estrutura de arquivos.

Implemente todo o código necessário, rode as verificações possíveis e corrija problemas identificados.

Ao terminar, apresente:

- Resumo dos componentes criados.
- Estrutura final de diretórios.
- Comandos para iniciar o projeto no Windows.
- Testes efetivamente executados e resultados.
- Funcionalidades que dependem de configuração ou execução adicional.
- Próximo comando que devo executar no VS Code.

**Importante:** Responda e documente tudo em português brasileiro. Mantenha identificadores de código e nomes de bibliotecas em inglês. Priorize soluções simples, reprodutíveis e adequadas a um trabalho acadêmico.

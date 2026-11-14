# Guia passo a passo para entender, executar e apresentar o projeto

Este documento é para você estudar antes da apresentação e também usar como roteiro de fala. O projeto está pronto e já foi executado com dados reais. Não é preciso refazer o experimento inteiro durante a aula: você pode mostrar os resultados salvos e fazer apenas uma demonstração curta.

## 1. A ideia em uma frase

**Queremos descobrir se uma avaliação escrita expressa uma opinião positiva ou negativa e comparar três maneiras de fazer isso: Naive Bayes, SVM e uma LLM.**

Exemplo: para a frase “Good case, Excellent value.”, a saída esperada é `positive`. Para “So there is no way for me to plug it in here in the US unless I go by a converter.”, a saída esperada é `negative`. As frases da base estão em inglês, mas a apresentação pode ser toda em português.

**O que falar:** “Nosso problema é classificação binária de sentimentos. O programa recebe uma frase de avaliação e devolve uma de duas classes: positiva ou negativa. Escolhemos esse problema porque permite comparar algoritmos clássicos com uma LLM usando exatamente as mesmas perguntas.”

## 2. O que os requisitos iniciais pediam e onde isso aparece

| Requisito | O que foi feito | Onde mostrar |
| --- | --- | --- |
| Problema e base reais | Classificação de sentimentos com o corpus público UCI Sentiment Labelled Sentences | `data/processed/summary.json`, `docs/metodologia.md` |
| Limpeza e divisão sem vazamento | Remoção de duplicatas antes de separar treino, validação e teste | `src/data/pipeline.py`, `data/splits/` |
| Pelo menos dois algoritmos clássicos | TF-IDF + Multinomial Naive Bayes e TF-IDF + SVM linear | `src/classical/training.py` |
| LLM zero-shot e few-shot | Cinco cenários: 0, 3, 5, 10 e 20 exemplos | `prompts/`, `src/llm/` |
| Mesmo teste e mesmas métricas | Os sete resultados usam os mesmos 447 textos de teste | `results/comparisons/comparison.csv` |
| Tempo, custo e rastreabilidade | Tempo por 100 textos, tokens, prompts, modelo e digest registrados | `results/llm/full/`, `results/comparisons/` |
| Execução reproduzível | Docker, configuração central, seed 42, arquivos de saída e testes | `compose.yaml`, `config/settings.yaml`, `tests/` |
| Entregas acadêmicas | Código, metodologia, relatório, gráficos e roteiro | `src/`, `docs/`, `results/figures/` |

O programa é uma ferramenta de experimentação por linha de comando. Não há site, cadastro de usuários nem banco de dados, porque isso não fazia parte do trabalho.

## 3. Entendendo os dados sem jargão

Usamos o [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentencese), com frases extraídas de avaliações da Amazon, do Yelp e do IMDb. A base original tem 3.000 frases: 1.500 positivas e 1.500 negativas. Sua licença é CC BY 4.0. O ZIP baixado é preservado em `data/raw/dataset.zip`, junto da origem e de um hash SHA-256, que funciona como uma “impressão digital” do arquivo.

Na preparação, 21 frases duplicadas foram removidas. Sobraram **2.979 textos**, sendo **1.491 negativos e 1.488 positivos**. Não havia textos vazios ou rótulos conflitantes nessa execução. Como as classes ficaram quase equilibradas, não foi aplicado balanceamento artificial.

Esses textos foram divididos em **2.085 para treino, 447 para validação e 447 para teste**, aproximadamente 70%/15%/15%. O sorteio preserva a proporção de classes e usa a seed 42: repetindo a preparação com os mesmos dados e essa seed, obtemos a mesma divisão. Os IDs das frases de cada parte ficam salvos em `data/splits/`.

Pense nas três partes assim:

- **Treino:** os algoritmos clássicos aprendem com essas frases; os exemplos few-shot também saem daqui.
- **Validação:** escolhemos parâmetros dos modelos clássicos sem consultar o teste.
- **Teste:** funciona como uma prova final. Todos os modelos respondem às mesmas 447 frases, e seus rótulos reais não entram nos prompts.

Duplicatas foram removidas **antes** da divisão para impedir que a mesma frase aparecesse no treino e na prova final. Isso é uma forma de evitar *vazamento de dados*: o sistema pareceria melhor do que é se já tivesse visto a resposta durante o treino.

**O que falar:** “A base tinha 3.000 avaliações curtas. Limpamos 21 duplicatas e fizemos uma divisão reproduzível em treino, validação e teste. O teste foi guardado para o fim e é o mesmo para todos os modelos, garantindo uma comparação mais justa.”

## 4. Como os dois modelos clássicos trabalham

Computadores não entendem diretamente uma frase como uma lista de números. Por isso, antes do classificador, usamos **TF-IDF**: ele transforma palavras e pares de palavras em números, atribuindo mais importância a termos informativos no conjunto de treino. A transformação fica dentro de um `Pipeline` do Scikit-learn, ajustado apenas com o treino. Assim, informações do teste não entram no vocabulário aprendido.

Depois do TF-IDF, comparamos:

1. **Multinomial Naive Bayes:** usa a frequência das palavras para estimar qual classe é mais provável. É simples e rápido.
2. **SVM linear:** procura uma fronteira que separe as frases positivas das negativas no espaço numérico criado pelo TF-IDF.

Testamos algumas configurações de cada modelo e escolhemos a de melhor F1 na validação. Para Naive Bayes, venceu `alpha=0.5`; para SVM, `C=10`. Só depois avaliamos os modelos no teste. Os modelos treinados ficam em `results/classical/` como arquivos `.joblib`.

**O que falar:** “Os modelos clássicos não recebem a frase como um humano receberia. Primeiro, TF-IDF converte o texto em números. Depois, Naive Bayes ou SVM aprendem a associar esses números às classes. Escolhemos seus parâmetros na validação e usamos o teste apenas uma vez para a avaliação final.”

**Observação para a disciplina:** Naive Bayes e SVM são métodos clássicos de aprendizado de máquina; eles não são redes neurais. A LLM é baseada em uma rede neural. A proposta do trabalho é usar os clássicos como referência para comparar com a LLM.

## 5. O que a LLM fez de diferente

Usamos o **Ollama** para executar localmente o modelo `llama3.2:3b`, com temperatura 0. O identificador exato do modelo foi registrado pelo digest `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`; a versão do Ollama usada foi 0.40.15. Temperatura 0 pede respostas mais estáveis, embora não garanta repetição perfeita em todo ambiente.

A LLM **não foi treinada ou ajustada com a nossa base**. Ela recebeu uma instrução para classificar cada frase e responder apenas `positive` ou `negative`. Fizemos cinco formas de enviar a instrução:

- **Zero-shot:** nenhuma frase de exemplo no prompt.
- **Few-shot 3, 5, 10 e 20:** incluímos exatamente essa quantidade de exemplos com rótulos, escolhidos de maneira determinística do treino e aproximadamente equilibrados entre as classes.

Os prompts completos estão em `prompts/zero_shot.txt` e `prompts/few_shot.txt`. A estrutura básica é a mesma; o que muda são os exemplos. A frase de teste é delimitada como dado a classificar, e seu rótulo real não é enviado. Respostas fora do formato esperado são registradas como inválidas. O código consegue falar tanto com Ollama quanto com uma API OpenAI-compatible, selecionada por configuração; a execução acadêmica aqui usou Ollama.

Cada resposta é salva imediatamente. Se uma execução longa for interrompida, o mesmo `--run-id` permite continuar sem repetir as chamadas já gravadas. Testes rápidos ficam em `results/llm/quick/`; execuções completas ficam em `results/llm/full/` e são as que entram na comparação final.

**O que falar:** “Zero-shot significa pedir a classificação sem dar exemplos. Few-shot significa mostrar alguns exemplos já rotulados dentro do próprio pedido. Isso não altera os pesos da LLM; apenas fornece contexto temporário para a resposta. Nenhum exemplo do teste foi usado no prompt.”

## 6. O que cada métrica quer dizer

Neste trabalho, `positive` é a classe positiva. Não basta olhar só uma porcentagem:

| Métrica | Tradução para a apresentação |
| --- | --- |
| Acurácia | Proporção de frases classificadas corretamente entre todas as frases testadas. |
| Precisão | Entre as frases que o modelo chamou de positivas, quantas eram realmente positivas? |
| Recall ou revocação | Entre as frases realmente positivas, quantas o modelo encontrou? |
| F1 | Um resumo que combina precisão e recall; cai quando um deles é muito baixo. |
| Matriz de confusão | Quadro com acertos e erros para cada classe. Mostra *que tipo* de erro ocorreu. |
| AUC-ROC | Avalia como um score numérico contínuo separa as classes em vários limites de decisão. |
| Cobertura | Proporção de respostas que vieram em formato utilizável. |
| Segundos por 100 textos | Tempo de inferência dividido pelo número de textos e multiplicado por 100. |

Naive Bayes forneceu probabilidades e SVM forneceu um score contínuo; por isso ambos têm AUC-ROC. A LLM respondeu apenas com palavras, sem um score confiável de confiança. **Não inventamos uma AUC para ela:** registramos esse campo como indisponível. As cinco execuções completas da LLM tiveram cobertura de 100%, sem falhas nem novas tentativas.

O custo direto de API do Ollama local é **não aplicável**. Isso não quer dizer que executar o computador seja grátis: energia e hardware têm custo, mas não havia dados suficientes para estimá-los sem inventar números. Uma API paga pode usar tarifas configuráveis e contagens reais de tokens.

**O que falar:** “Acurácia diz quantos acertos houve no total, mas precisão e recall revelam erros escondidos. A matriz de confusão mostra quais classes foram confundidas. Para a LLM, a AUC não é calculada porque ela produziu rótulos textuais, não probabilidades comparáveis.”

## 7. Resultados reais que você pode apresentar

Todos os números abaixo vêm das **mesmas 447 frases de teste**. “s/100” é o tempo de inferência normalizado para 100 frases no ambiente usado; não é um benchmark universal de velocidade.

| Modelo e estratégia | Acurácia | F1 | AUC-ROC | s/100 |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes + TF-IDF | 83,45% | 0,8318 | 0,9123 | 0,0082 |
| SVM + TF-IDF | 83,45% | 0,8341 | 0,9186 | 0,0053 |
| LLM zero-shot | **97,54%** | **0,9756** | indisponível | 38,30 |
| LLM few-shot 3 | 93,96% | 0,9359 | indisponível | 39,11 |
| LLM few-shot 5 | 53,47% | 0,1261 | indisponível | 39,73 |
| LLM few-shot 10 | 91,05% | 0,9020 | indisponível | 44,39 |
| LLM few-shot 20 | 95,75% | 0,9565 | indisponível | 42,81 |

O resultado mais curioso é **few-shot 5**. Ele respondeu `negative` para **432 das 447 frases**, inclusive para **208 frases que eram positivas**. Por isso a acurácia caiu para 53,47% e o recall da classe positiva caiu para apenas 6,73%. A precisão positiva de 100% pode parecer ótima isoladamente, mas só 15 frases foram chamadas de positivas. É o exemplo perfeito de por que precisamos de várias métricas.

Os resultados **não mostram que “cinco exemplos sempre pioram a LLM”**. Testamos uma seleção determinística de exemplos, em uma ordem, com um modelo e uma base. A composição e a ordem do prompt podem influenciar bastante. Também não podemos afirmar que a LLM nunca viu frases da base antes: esse corpus é público desde 2015 e pode ter aparecido no pré-treinamento. Para uma conclusão mais forte, precisaríamos repetir com outras seleções e testar em uma base externa.

Os gráficos já estão em `results/figures/`: barras de acurácia, F1 e tempo; matrizes de confusão; curvas ROC dos modelos clássicos. Os números completos estão em `results/comparisons/comparison.csv` e a análise das diferenças em `results/comparisons/analysis.md`.

**O que falar:** “O zero-shot teve o melhor resultado neste teste, mas a inferência da LLM foi muito mais lenta que a dos modelos clássicos. Mais exemplos não produziram uma melhora contínua: com cinco exemplos houve um forte viés para a classe negativa. Isso é um resultado observado nesta configuração, não uma regra geral.”

## 8. Como o projeto está organizado

```text
config/          configurações: base, seed, backend e modelo
data/raw/        arquivo original baixado
data/processed/  dados limpos e resumo exploratório
data/splits/     treino, validação, teste e IDs
src/data/        download, limpeza e divisão
src/classical/   treinamento e avaliação de Naive Bayes e SVM
src/llm/         clientes HTTP, prompts e execução dos cenários
src/evaluation/  métricas, comparação e gráficos
prompts/         texto enviado à LLM
results/         modelos, respostas, métricas e figuras
tests/           testes automatizados
docs/            metodologia, relatório e roteiro de apresentação
notebooks/       exploração visual dos dados no JupyterLab
```

O arquivo `src/cli.py` é a porta de entrada dos comandos. `Dockerfile` define o ambiente Linux com Python 3.12 e bibliotecas; `compose.yaml` inicia o serviço `ml` e, quando solicitado, o serviço opcional `ollama`. O código e os resultados ficam na pasta do projeto, mesmo quando os containers são encerrados.

**O que falar:** “Separamos as responsabilidades: uma parte cuida dos dados, outra treina os modelos clássicos, outra conversa com a LLM, e outra calcula métricas e gráficos. O Docker faz o ambiente funcionar da mesma forma em máquinas Windows que tenham Docker Desktop e WSL 2.”

## 9. Como executar do zero no Windows e no VS Code

Abra a pasta `C:\repositories\redes-neurais` no VS Code e abra **Terminal > Novo Terminal**. Os comandos abaixo são para PowerShell. Antes, confirme que Docker Desktop está aberto e usando WSL 2. Se ainda não tiver WSL 2, instale-o com `wsl --install` em PowerShell administrativo e reinicie quando solicitado. As extensões Docker, Python e Dev Containers do VS Code ajudam a navegar pelo projeto.

### 9.1 Preparar o ambiente

```powershell
Copy-Item .env.example .env
docker compose build
docker compose up -d ml
docker compose exec ml python -m src.cli --help
```

O primeiro comando cria um arquivo local para variáveis de ambiente. **Se `.env` já existir, não copie novamente por cima dele.** O Docker baixa bibliotecas e constrói a imagem na primeira execução; isso pode levar alguns minutos. `ml` é o container que executa Python e JupyterLab. Não é necessário configurar uma chave de API para a parte clássica.

### 9.2 Reproduzir os modelos clássicos

```powershell
docker compose exec ml python -m src.cli download-data
docker compose exec ml python -m src.cli prepare-data
docker compose exec ml python -m src.cli train-classical
docker compose exec ml python -m src.cli evaluate-classical
docker compose exec ml python -m src.cli compare
```

Nessa ordem: baixa o ZIP, limpa e divide os textos, treina os dois modelos, faz a prova final e gera comparação e gráficos. Se quiser executar essa parte em um comando, use `docker compose exec ml python -m src.cli run-all`. **`run-all` sem `--with-llm` não executa a LLM.**

### 9.3 Iniciar e usar a LLM local

```powershell
docker compose --profile llm up -d
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ml python -m src.cli run-llm --strategy zero-shot --limit 10 --run-id demonstracao
docker compose exec ml python -m src.cli run-llm --strategy few-shot --shots 5 --limit 10 --run-id demonstracao
```

O serviço Ollama é opcional e fica desligado quando você trabalha só com os modelos clássicos. O modelo é baixado separadamente; ele não está embutido na imagem Docker. Os comandos com `--limit 10` são uma demonstração rápida: processam somente dez frases e gravam os resultados em `results/llm/quick/`. **Não use essa amostra pequena como resultado acadêmico final.** Para executar novamente o experimento completo, sem `--limit`:

```powershell
docker compose exec ml python -m src.cli run-llm --strategy all --run-id minha-execucao-completa
docker compose exec ml python -m src.cli compare
```

Isso faz até **2.235 classificações** (447 frases × 5 estratégias) e pode demorar bastante em CPU. Os resultados completos deste projeto já estão salvos; para apresentar, basta usar o CSV e os gráficos existentes. Se interromper a execução, repita o comando com o **mesmo** `--run-id` para continuar. Uma GPU NVIDIA configurada no Docker Desktop/WSL 2 pode ser solicitada pelo arquivo adicional `compose.gpu.yaml`, conforme o README.

### 9.4 Conferir qualidade, abrir o notebook e encerrar

```powershell
docker compose exec ml pytest
docker compose exec ml ruff check src tests
docker compose exec ml jupyter server list
docker compose down
```

Os testes verificam, entre outras coisas, limpeza, divisão reproduzível, prompts, clientes LLM simulados e retomada de execução. A última verificação registrada foi de **9 testes aprovados** e Ruff sem problemas. `jupyter server list` mostra a URL e o token temporário do JupyterLab; abra `http://localhost:8888` no navegador e use esse token para explorar `notebooks/analise_exploratoria.ipynb`. Rode `docker compose down` **somente ao terminar**; os arquivos de `data/` e `results/` continuam no projeto.

Se aparecer “dados não preparados”, execute `prepare-data`. Se a LLM estiver indisponível, confira se o perfil `llm` iniciou e se `docker compose exec ollama ollama list` mostra o modelo. Para outras dúvidas, consulte `README.md`.

## 10. Sugestão de apresentação para a turma e o professor

Você pode transformar cada etapa abaixo em um slide. Os trechos em “Fala sugerida” são um ponto de partida: leia em voz alta, adapte ao seu jeito e não precise decorar palavra por palavra.

### Slide 1 — Título e pergunta do trabalho

**Mostre:** “Classificação de sentimentos: modelos clássicos versus LLM” e um exemplo curto de avaliação positiva e negativa.

**Fala sugerida:** “Bom dia. Nosso trabalho pergunta se conseguimos identificar automaticamente o sentimento de uma avaliação escrita e como métodos clássicos se comparam a uma LLM. A resposta do sistema é sempre `positive` ou `negative`.”

### Slide 2 — Base de dados

**Mostre:** origem UCI, Amazon/Yelp/IMDb, 3.000 frases originais, três exemplos reais e a distribuição quase meio a meio após limpeza.

**Fala sugerida:** “Escolhemos uma base pública de avaliações reais, com mil frases de cada origem. Ela tinha 3.000 frases. Removemos 21 duplicatas, ficando com 2.979. As duas classes ficaram praticamente equilibradas, então não precisávamos inventar exemplos nem balancear artificialmente.”

### Slide 3 — Preparação justa dos dados

**Mostre:** `2.085 treino → 447 validação → 447 teste` e a seed 42.

**Fala sugerida:** “Dividimos os dados em três partes. O treino ensina, a validação ajuda a escolher configurações e o teste é a prova final. Removemos duplicatas antes de dividir para impedir que uma mesma frase aparecesse nos dois lados. O teste foi exatamente o mesmo para todos os modelos.”

### Slide 4 — Modelos clássicos

**Mostre:** `frase → TF-IDF → Naive Bayes ou SVM → positive/negative`.

**Fala sugerida:** “TF-IDF transforma o texto em números. Naive Bayes usa padrões de frequência das palavras; SVM procura uma separação entre frases positivas e negativas. Escolhemos os parâmetros pelo F1 da validação, sem mexer no teste.”

### Slide 5 — LLM e estratégias

**Mostre:** modelo `llama3.2:3b`, zero-shot e 3/5/10/20 exemplos. Mostre um trecho de `prompts/zero_shot.txt` e `prompts/few_shot.txt`, sem precisar mostrar o código inteiro.

**Fala sugerida:** “Usamos uma LLM local pelo Ollama. Zero-shot pede a resposta sem exemplos; few-shot acrescenta exemplos já rotulados retirados apenas do treino. Não fizemos treinamento adicional da LLM. A pergunta de teste não carrega sua resposta verdadeira.”

### Slide 6 — Como avaliamos

**Mostre:** acurácia, precisão, recall, F1, matriz de confusão, AUC e tempo por 100 frases. Explique `positive` como classe positiva.

**Fala sugerida:** “Acurácia conta acertos gerais, mas pode esconder um modelo que só escolhe uma classe. Por isso olhamos também precisão, recall, F1 e matriz de confusão. AUC foi calculada só para os modelos que dão scores numéricos; a LLM retorna palavras, então sua AUC ficou indisponível.”

### Slide 7 — Resultado principal

**Mostre:** `results/figures/comparison_accuracy.png` e a tabela resumida da seção 7.

**Fala sugerida:** “Naive Bayes e SVM empataram em aproximadamente 83,45% de acurácia. O zero-shot chegou a 97,54% neste teste. A LLM acertou mais, mas levou dezenas de segundos por 100 frases, enquanto os modelos clássicos levaram milésimos de segundo no ambiente medido.”

### Slide 8 — O caso inesperado dos cinco exemplos

**Mostre:** `results/figures/final-ollama-few-shot-5_confusion.png` e o F1 de 0,1261.

**Fala sugerida:** “Com cinco exemplos, a LLM caiu para 53,47% de acurácia. Ela respondeu negativo em 432 de 447 casos e deixou de reconhecer 208 avaliações positivas. Mesmo tendo precisão positiva de 100%, o recall foi só 6,73%. Isso mostra por que uma métrica isolada pode enganar e por que a escolha dos exemplos no prompt importa.”

### Slide 9 — Limitações e conclusão

**Mostre:** uma frase para cada limite: corpus público e curto; uma única seleção few-shot; tempo dependente do hardware; custo local não estimado.

**Fala sugerida:** “Não podemos concluir que zero-shot sempre vence ou que cinco exemplos sempre pioram. A base é pública e pode ter sido vista no pré-treinamento da LLM; também testamos uma única seleção de exemplos. Nossa conclusão vale para este modelo, esta base e este ambiente. Um próximo passo seria testar em outro corpus e repetir a seleção few-shot com outras seeds e ordens.”

### Slide 10 — Demonstração e perguntas

**Mostre:** no terminal, `docker compose exec ml python -m src.cli compare`; depois abra o CSV ou um gráfico. Se houver tempo e Ollama já estiver ativo, mostre o comando rápido zero-shot com `--limit 10`.

**Fala sugerida:** “O projeto pode ser reproduzido com Docker. Estes arquivos guardam a configuração, as respostas e os gráficos. Vou mostrar a comparação salva e, se o tempo permitir, uma execução curta. Obrigado; fico à disposição para perguntas.”

## 11. Perguntas que podem aparecer

**“Por que o trabalho é de Redes Neurais se há Naive Bayes e SVM?”** Porque esses dois são referências clássicas para medir a diferença em relação à LLM, que usa rede neural. Não apresente Naive Bayes ou SVM como redes neurais.

**“A LLM foi treinada com as 2.085 frases?”** Não. As frases de treino foram usadas para escolher exemplos dos prompts few-shot; os pesos da LLM não foram alterados. Os algoritmos clássicos, sim, foram ajustados com esse conjunto.

**“Por que usar validação se já existe teste?”** Para escolher parâmetros sem olhar a prova final. Se escolhêssemos parâmetros pelo teste, a avaliação ficaria otimista.

**“Por que cinco exemplos foram tão ruins?”** Nessa seleção e ordem, o modelo passou a responder quase sempre `negative`. O experimento mostra o comportamento, mas não identifica uma causa única. Para investigar, repetiríamos com outras seleções e ordens.

**“Por que não há AUC da LLM?”** AUC precisa de um score contínuo comparável entre as classes. O prompt pediu somente um rótulo textual; usar esse rótulo como se fosse probabilidade produziria uma métrica inadequada.

**“O custo do Ollama foi zero?”** Não houve cobrança por chamada de API local. Energia, memória, tempo de máquina e hardware têm custos, mas não foram convertidos em dinheiro sem medições confiáveis.

**“Os resultados da LLM provam que ela generaliza melhor?”** Não. Ela teve melhor resultado neste teste, mas o corpus é público e poderia estar no pré-treinamento. Precisaríamos de uma base externa inédita para sustentar uma afirmação mais ampla.

## 12. Checklist rápido antes da aula

- Confirme que Docker Desktop está aberto e que `docker compose ps` mostra `ml` saudável; inicie Ollama somente se for fazer demonstração ao vivo da LLM.
- Deixe `results/comparisons/comparison.csv` e `results/figures/comparison_accuracy.png` abertos ou fáceis de localizar.
- Ensaiar a diferença entre treino, validação e teste, e entre zero-shot e few-shot.
- Lembrar que **os números da tabela são do teste completo**, enquanto `--limit 10` é só demonstração.
- Lembrar da principal ressalva: os resultados são desta base, deste modelo e desta seleção de exemplos.

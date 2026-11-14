# Relatório técnico — classificação de sentimentos

## Introdução e objetivo

Comparar métodos clássicos e LLM na classificação binária de avaliações.

## Base, atributos e rótulos

UCI Sentiment Labelled Sentences; texto é o atributo, sentimento binário é o rótulo. Fonte, licença e citação em `docs/metodologia.md`. A base bruta tem 3.000 frases; 21 duplicatas foram removidas, restando 2.979 textos (1.491 negativos, 1.488 positivos). Por origem: Yelp 996, IMDb 996, Amazon 987. Exemplos reais: “So there is no way for me to plug it in here in the US unless I go by a converter.” (`negative`), “Good case, Excellent value.” (`positive`) e “Great for the jawbone.” (`positive`).

## Preparação e divisão

Limpeza de inválidos, duplicatas e rótulos conflitantes; divisão estratificada 70/15/15 com seed 42. Não houve textos inválidos nem rótulos conflitantes. Treino: 2.085; validação: 447; teste: 447. Comprimento médio 64,9 caracteres, mediana 55, mínimo 5 e máximo 477. As classes diferem por apenas três amostras; não se aplicou balanceamento.

## Modelos e prompting

TF-IDF + MultinomialNB e TF-IDF + LinearSVC, com ajuste por F1 de validação. NB selecionou `alpha=0.5` (F1 de validação 0,8344); SVM selecionou `C=10` (F1 de validação 0,8553). LLM local Ollama 0.40.15, modelo `llama3.2:3b`, digest `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`, temperatura 0, máximo de 16 tokens por resposta. Executaram-se zero-shot e few-shot de 3, 5, 10 e 20 exemplos do treino. Os demais parâmetros e os IDs dos exemplos estão nos manifests de `results/llm/full`. Os prompts literais estão em `prompts/`.

## Métricas e resultados

Classe positiva: `positive`. Acurácia, precisão, recall, F1, AUC-ROC quando houver score contínuo, matriz de confusão, cobertura e tempo/100. No teste de 447 frases:

| Modelo | Acurácia | Precisão | Recall | F1 | AUC-ROC | s/100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Bayes | 0,8345 | 0,8433 | 0,8206 | 0,8318 | 0,9123 | 0,0082 |
| SVM | 0,8345 | 0,8341 | 0,8341 | 0,8341 | 0,9186 | 0,0053 |
| LLM zero-shot | 0,9754 | 0,9649 | 0,9865 | 0,9756 | indisponível | 38,30 |
| LLM few-shot 3 | 0,9396 | 0,9949 | 0,8834 | 0,9359 | indisponível | 39,11 |
| LLM few-shot 5 | 0,5347 | 1,0000 | 0,0673 | 0,1261 | indisponível | 39,73 |
| LLM few-shot 10 | 0,9105 | 0,9946 | 0,8251 | 0,9020 | indisponível | 44,39 |
| LLM few-shot 20 | 0,9575 | 0,9766 | 0,9372 | 0,9565 | indisponível | 42,81 |

Todos os cenários tiveram cobertura 100%, zero falhas de requisição e zero retries. As matrizes e curvas ROC disponíveis estão em `results/figures`, a tabela completa em `results/comparisons/comparison.csv` e a análise de diferenças em `results/comparisons/analysis.md`. AUC da LLM é indisponível para saída textual binária. O custo direto de API para Ollama local não se aplica; energia e infraestrutura não foram estimadas.

## Discussão crítica

NB e SVM empataram em acurácia; o SVM teve F1 cerca de 0,0023 maior e AUC cerca de 0,0063 maior. Essa diferença pequena em um teste de 447 frases não sustenta uma conclusão forte de superioridade. A LLM zero-shot superou os dois modelos clássicos em acurácia neste teste, mas exigiu cerca de 38 segundos por 100 textos contra milésimos de segundo para os modelos clássicos no mesmo ambiente. Essa diferença de tempo depende do hardware e da carga do container.

Zero-shot também superou todas as versões few-shot. Com 3, 5, 10 e 20 exemplos, a acurácia variou em relação ao zero-shot em aproximadamente −3,58, −44,07, −6,49 e −1,79 pontos percentuais, respectivamente. O caso de 5 exemplos colapsou para a classe `negative`: 432 de 447 predições foram negativas, embora o prompt contivesse duas frases negativas e três positivas. Sua precisão positiva de 1,0 é enganosa isoladamente, pois o recall positivo caiu para 0,0673. Isso mostra sensibilidade à composição e à ordem dos exemplos nesta única seleção determinística; não demonstra que cinco exemplos sejam geralmente piores. Um estudo adicional com múltiplas seeds e ordens seria necessário para estimar variabilidade.

Os resultados muito altos da LLM devem ser interpretados com cautela: a base UCI é pública desde 2015 e pode ter aparecido no pré-treinamento do modelo. Não há como comprovar ausência de exposição. Os CSVs de predições permitem análise de falsos positivos e negativos caso a caso.

## Pontos positivos, negativos e limitações

Pontos positivos: splits persistidos, prompts auditáveis e pipeline de vetorização sem vazamento. Limitações: frases curtas e pouco ambíguas, possível presença do corpus público no pré-treinamento da LLM, dependência de hardware e ausência de probabilidades calibradas da LLM. **Pendente:** adicionar limitações observadas na execução.

## Conclusão e próximos passos

Neste corpus e configuração, zero-shot teve a maior acurácia e F1, enquanto os modelos clássicos foram muito mais rápidos. Aumentar o número de exemplos no prompt não trouxe ganho monotônico e uma seleção causou colapso de classe. Próximos passos: validação em corpus externo, repetição few-shot com múltiplas seleções e ordens, análise de erros por domínio e aferição em hardware comparável.

## Referências

Kotzias, D. et al. *From Group to Individual Labels Using Deep Features*. KDD, 2015. Dataset: https://doi.org/10.24432/C57604.

# Roteiro de apresentação (02 e 04/12/2026)

1. Problema e motivação: classificação binária de avaliações.
2. Dataset UCI: origem, licença, volume, exemplos reais e distribuição após limpeza.
3. Método: limpeza, prevenção de vazamento, divisão 70/15/15.
4. Modelos clássicos: TF-IDF + NB e TF-IDF + SVM; seleção por validação.
5. LLM: backend e modelo exato, zero-shot, few-shot 3/5/10/20, exemplos só do treino.
6. Métricas: classe positiva, cobertura, AUC apenas com scores contínuos, tempo/100 e custo quando disponível.
7. Resultados: 447 textos no teste; NB e SVM com 0,8345 de acurácia; LLM zero-shot com 0,9754; few-shot 3/5/10/20 com 0,9396/0,5347/0,9105/0,9575. Mostrar tabela, matrizes, acurácia, F1 e tempo de `results/figures`.
8. Discussão: few-shot 5 previu 432 negativos em 447 textos; destacar recall positivo de 0,0673, seleção de exemplos, custo direto de API não aplicável e possível exposição da base pública no pré-treinamento.
9. Conclusão: zero-shot foi o melhor neste corpus e configuração; clássicos foram muito mais rápidos; mais exemplos não garantiram melhora. Próximos passos: corpus externo e múltiplas seeds/ordens. Abrir para perguntas.

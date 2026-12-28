# 10. Resultado final

O limite de decisão foi escolhido pelo retorno financeiro e o modelo foi avaliado uma única vez no teste.

- AUC de 0,91, recall de 80% e precisão de 71%
- Economia líquida projetada de US$ 2,9 milhões por ano
- Investimento de US$ 3 milhões e ROI de 96%

<p align="center">
  <img src="../imagens/curva_pr.png" width="600" alt="Curva precisão x recall no teste, muito acima do sorteio, com o ponto escolhido em 80% de recall e 71% de precisão">
</p>

Curva precisão x recall no teste (precisão média de 0,87). O ponto escolhido é o limite de decisão definido
na validação, pelo melhor retorno financeiro.

<p align="center">
  <img src="../imagens/retorno.png" width="600" alt="Investimento e economia líquida por ano">
</p>

Projeção de um ano, supondo que o RH retenha 30% das saídas identificadas, a US$ 5 mil por ação.

📄 **[Relatório completo](Desempenho-do-Modelo.pdf)** · 📓 **[Notebook](../scripts/10-model_performance.ipynb)**

---

[← Ajuste fino](../09_Fine_Tuning/README.md) · [Início](../README.md)

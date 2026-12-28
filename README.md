# Rotatividade de Funcionários

**Quem tem risco de sair da empresa, e quanto se economiza agindo antes?**

**[▶ Testar a aplicação](https://rotatividade-funcionarios-matheusvlribeiro.streamlit.app/)**

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `Optuna` · `AUC` · `Curva ROC`

![Aplicação: lista de funcionários ordenada pelo risco de saída](imagens/aplicacao.png)

## O problema

Em uma base de 1.761 funcionários, **30% saíram**, um custo estimado de **US$ 24,4 milhões**. O RH
precisa saber em quem agir antes que a saída aconteça.

## Resultado

XGBoost ajustado, avaliado uma única vez em 441 funcionários que o modelo nunca tinha visto
(AUC de 0,91): **identifica 8 em cada 10 saídas**, e 7 em cada 10 alertas estão certos.

<p align="center">
  <img src="imagens/resultado.png" width="640" alt="Recall de 80% e precisão de 71% no teste">
</p>

<p align="center">
  <img src="imagens/curva_pr.png" width="640" alt="Curva precisão x recall no teste, muito acima do sorteio, com o ponto escolhido em 80% de recall e 71% de precisão">
</p>

Curva precisão x recall no teste (precisão média de 0,87). O ponto escolhido é o limite de decisão definido
na validação, pelo melhor retorno financeiro.

## Retorno financeiro

<p align="center">
  <img src="imagens/retorno.png" width="640" alt="Investimento de US$ 3,0 milhões e economia líquida de US$ 2,9 milhões por ano">
</p>

Projeção de um ano para a base toda, supondo que o RH retenha 30% das saídas identificadas, a um
custo de US$ 5 mil por ação.

## O que mais pesa na previsão

<p align="center">
  <img src="imagens/fatores.png" width="640" alt="Hora extra, satisfação geral e opções de ações são os fatores de maior peso">
</p>

Peso de cada variável nas previsões do modelo. Indica associação, não causa.

## Conclusão

- **O modelo se paga:** ROI de 96%, cerca de US$ 2,9 milhões de economia líquida por ano.
- **Onde o RH pode olhar primeiro:** hora extra, satisfação e opções de ações.
- **Próximo passo:** medir com o RH a taxa de retenção e o custo de cada ação, hoje suposições.

## Como foi feito

O projeto foi dividido em etapas. Clique em cada uma para ver o que foi feito, o relatório e o notebook.

| Passo | Etapa | Em resumo |
|:---:|---|---|
| 00 | [Introdução](00_Introducao/README.md) | O problema de RH e o que seria entregue |
| 01 | [Planejamento (CRISP-DM)](01_CRISP/README.md) | Problema de negócio e plano da solução |
| 02 | [Retorno financeiro](02_ROI/README.md) | Quanto as saídas custam e quando o modelo se paga |
| 03 | [Qualidade dos dados](03_Qualidade_dos_Dados/README.md) | Conhecer a base e separar o teste |
| 04 | [Criação de variáveis](04_Engenharia_de_Features/README.md) | Hipóteses sobre o que leva alguém a sair |
| 05 | [Análise exploratória](05_Analise_Exploratoria/README.md) | O quanto cada variável separa quem sai de quem fica |
| 06 | [Seleção de variáveis](06_Selecao_de_Features/README.md) | Ficar só com o que ajuda o modelo |
| 07 | [Preparação dos dados](07_Preparacao_dos_Dados/README.md) | Escalas, categorias e separação da validação |
| 08 | [Modelagem](08_Modelos_de_ML/README.md) | Comparação de quatro algoritmos |
| 09 | [Ajuste fino](09_Fine_Tuning/README.md) | Busca dos melhores hiperparâmetros |
| 10 | [Resultado final](10_Desempenho_Tecnico/README.md) | Limite de decisão, teste e retorno |

Depois do resultado final, o modelo virou uma [aplicação web](https://rotatividade-funcionarios-matheusvlribeiro.streamlit.app/)
([código](aplicacao/app.py)). A análise completa está no [notebook principal](scripts/analise-rotatividade.ipynb).

<details>
<summary><b>Como reproduzir</b></summary>

O projeto usa **Python 3.12.0**, indicado no arquivo `.python-version` (lido automaticamente pelo
pyenv). Na pasta do projeto, crie o ambiente virtual e instale as bibliotecas:

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Depois, abra os notebooks da pasta `scripts/` no VS Code ou no Jupyter e execute as células.

Para rodar a página na sua máquina:

```bash
pip install -r aplicacao/requirements.txt
streamlit run aplicacao/app.py --server.address localhost
```

As figuras deste README são geradas por `python imagens/gerar_figuras.py`.

</details>

## Dados

Versão balanceada do dataset público e fictício
[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
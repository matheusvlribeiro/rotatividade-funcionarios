# Rotatividade de Funcionários

**Quem tem risco de sair da empresa, e quanto se economiza agindo antes?** Projeto de ciência de dados
do início ao fim: do problema de negócio a uma aplicação publicada.

**[▶ Testar a aplicação](https://rotatividade-funcionarios-matheusvlribeiro.streamlit.app/)**

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `Optuna` · `Streamlit`

![Aplicação: lista de funcionários ordenada pelo risco de saída](imagens/aplicacao.png)

## O problema

Em uma base de 1.761 funcionários, **30% saíram**, um custo estimado de **US$ 24,4 milhões**. O RH
precisa saber em quem agir antes que a saída aconteça.

## Resultado

XGBoost ajustado, avaliado uma única vez em 441 funcionários que o modelo nunca tinha visto
(AUC de 0,91; sem os registros suspeitos, 0,83).

Parte das saídas da base tem valores que não aparecem em quem ficou (como satisfação igual a 0),
sinal de registros artificiais. Por isso o resultado é mostrado também sem essas linhas, que é a
**expectativa realista**.

<p align="center">
  <img src="imagens/resultado.png" width="640" alt="Recall de 80% e precisão de 71% no teste completo; 64% e 51% sem registros suspeitos">
</p>

## Retorno financeiro

<p align="center">
  <img src="imagens/retorno.png" width="640" alt="Economia líquida de US$ 2,9 milhões no teste completo e US$ 1,4 milhão sem registros suspeitos">
</p>

Projeção de um ano para a base toda, supondo que o RH retenha 30% das saídas identificadas, a um
custo de US$ 5 mil por ação.

## O que mais pesa na previsão

<p align="center">
  <img src="imagens/fatores.png" width="640" alt="Hora extra, satisfação geral e opções de ações são os fatores de maior peso">
</p>

Peso de cada variável nas previsões do modelo. Indica associação, não causa.

## Conclusão

- **O modelo se paga mesmo no cenário realista:** ROI de cerca de 40% (96% no teste completo).
- **Onde o RH pode olhar primeiro:** hora extra, satisfação e opções de ações.
- **Próximo passo:** medir com o RH a taxa de retenção e o custo de cada ação, hoje suposições, e
  confirmar a origem dos registros suspeitos.

## Como foi feito

Entendimento do negócio → qualidade dos dados → criação e seleção de variáveis → comparação de
quatro algoritmos → ajuste de hiperparâmetros → escolha do limite de decisão pelo retorno → teste →
aplicação web.

<details>
<summary><b>Relatórios e notebooks de cada etapa</b></summary>

| Arquivo | O que tem |
|---|---|
| [Introdução](00_Introducao/Introducao.pdf) | O problema, as etapas e a entrega do projeto |
| [CRISP-DM](01_CRISP/CRISP-DM.pdf) | O método, o problema de negócio e o planejamento da solução |
| [ROI](02_ROI/ROI.pdf) | Métricas de classificação, limiar de decisão e retorno financeiro |
| [Qualidade dos dados](03_Qualidade_dos_Dados/Qualidade-dos-Dados.pdf) | Tipos, separação dos dados, estatística descritiva, distribuições e variáveis promissoras |
| [Engenharia de features](04_Engenharia_de_Features/Engenharia-de-Features.pdf) | Mapa mental, hipóteses, variáveis criadas e cuidados antes de modelar |
| [Análise exploratória](05_Analise_Exploratoria/Analise-Exploratoria.pdf) | Separabilidade, análises bivariada e multivariada e candidatas para a seleção |
| [Seleção de features](06_Selecao_de_Features/Selecao-de-Features.pdf) | Filtros, Boruta e as 24 variáveis que seguem para a preparação |
| [Preparação dos dados](07_Preparacao_dos_Dados/Preparacao-dos-Dados.pdf) | Separação da validação, outliers, normalidade, scalers e encoders |
| [Modelos de machine learning](08_Modelos_de_ML/Modelos-de-ML.pdf) | Métricas, os algoritmos explicados com figuras e a escolha do XGBoost |
| [Ajuste fino](09_Fine_Tuning/Ajuste-Fino.pdf) | Cross-validation, busca de hiperparâmetros e XGBoost x Random Forest |
| [Desempenho do modelo](10_Desempenho_Tecnico/Desempenho-do-Modelo.pdf) | Limite de decisão, curvas ROC e precisão x recall, resultado no teste |
| [Aplicação web](aplicacao/app.py) | Página em Streamlit, com o modelo salvo em JSON e a mesma preparação do notebook |
| [Notebook principal](scripts/analise-rotatividade.ipynb) | A análise completa, atualizada a cada etapa |
| [Notebook: baseline e ROI](scripts/00-baseline.ipynb) | Versão com o custo das saídas e os cenários de retorno |
| [Notebook: qualidade dos dados](scripts/03-data_quality.ipynb) | Versão até a análise de qualidade e a estatística descritiva |
| [Notebook: engenharia de features](scripts/04-feature_engineering.ipynb) | Versão até a criação das novas variáveis |
| [Notebook: análise exploratória](scripts/05-exploratory_data_analysis.ipynb) | Versão até a análise univariada, bivariada e multivariada |
| [Notebook: seleção de features](scripts/06-feature_selection.ipynb) | Versão até os filtros, o Boruta e a lista final de variáveis |
| [Notebook: preparação dos dados](scripts/07-data_preparation.ipynb) | Versão até a normalização e a codificação das categóricas |
| [Notebook: modelos de ML](scripts/08-machine_learning.ipynb) | Versão até a comparação dos modelos e a escolha |
| [Notebook: ajuste fino](scripts/09-fine_tuning.ipynb) | Versão até a busca de hiperparâmetros |
| [Notebook: desempenho](scripts/10-model_performance.ipynb) | Versão completa, com o limite de decisão e o teste |

</details>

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
O [relatório de qualidade dos dados](03_Qualidade_dos_Dados/Qualidade-dos-Dados.pdf) detalha os registros suspeitos.

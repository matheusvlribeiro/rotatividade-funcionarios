# Rotatividade de Funcionários

Projeto de ciência de dados, do início ao fim, para **prever quais funcionários têm risco de deixar a
empresa** e estimar quanto dinheiro se economiza agindo antes. O trabalho segue o método CRISP-DM.

**[Testar a aplicação](https://rotatividade-funcionarios-matheusvlribeiro.streamlit.app/)**

## Problema de negócio

Cada saída custa recrutamento, treinamento, produtividade e conhecimento, e isso reduz a margem da
empresa. O objetivo é ajudar o RH a diminuir a rotatividade. A entrega é uma [página web](https://rotatividade-funcionarios-matheusvlribeiro.streamlit.app/) em que o RH
envia um arquivo `.csv`, ou preenche os dados de uma pessoa, e vê o risco de saída.

## Situação atual (baseline)

| Indicador | Valor |
|---|---|
| Funcionários na base | 1.761 |
| Saídas | 528 (30%) |
| Custo médio por saída | US$ 46.195 |
| Custo total das saídas | US$ 24,4 milhões |

O custo de cada saída é uma premissa: 40%, 100% ou 200% do salário anual, conforme o nível do cargo.
Nas simulações de retorno, o *recall* define o tamanho da economia, enquanto a *precision*, a taxa de
retenção do RH e o custo de cada ação definem o ROI.

## Resultado do modelo

XGBoost ajustado, com limite de decisão de 22%, avaliado uma única vez em 441 funcionários que o
modelo nunca tinha visto.

| Teste | Recall | Precisão | Retorno sobre o custo da ação |
|---|---|---|---|
| Todas as linhas | 80% | 71% | cerca de 96% |
| Sem as linhas suspeitas (expectativa realista) | 64% | 51% | cerca de 40% |

A AUC no teste completo é 0,91. O retorno supõe 30% de retenção e US$ 5 mil por ação, valores ainda
não medidos. As "linhas suspeitas" são explicadas em [Qualidade dos dados](#qualidade-dos-dados-principais-achados).

## Qualidade dos dados: principais achados

A análise das colunas usa somente o treino (1.320 linhas), separado do teste de forma estratificada.

- **Não há valores vazios**, mas há valores suspeitos, como zero em notas de satisfação e no nível do
  cargo, ou mais anos de empresa do que de carreira.
- **194 das 396 saídas (49%)** têm ao menos um valor ou uma inconsistência que não aparece em ninguém
  que ficou. Um modelo pode aprender esse atalho e parecer melhor do que é.
- **Candidatas mais promissoras**, desconsiderando essas linhas: hora extra, cargo, estado civil,
  salário, nível do cargo, idade, tempo de carreira, de casa, de função e com o gestor, e opções de
  ações. Várias delas são correlacionadas entre si.
- **O custo por saída é muito assimétrico** (base completa): a média é de US$ 46.195, a mediana de US$ 16.166.
  Isso muda a conta de quando vale a pena agir.

## Andamento

- [x] Entendimento do negócio e planejamento da solução
- [x] Cálculo do baseline e simulação do ROI
- [x] Qualidade dos dados e análise descritiva
- [x] Engenharia de variáveis
- [x] Análise exploratória
- [x] Seleção de variáveis
- [x] Preparação dos dados
- [x] Modelagem
- [x] Ajuste fino
- [x] Avaliação no teste
- [x] Página web

## Conteúdo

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

## Dados

[`dataset/hr_attrition.csv`](dataset/hr_attrition.csv) é uma versão balanceada do dataset público e
fictício [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset),
criado por cientistas de dados da IBM. A versão original tem 1.470 linhas e 237 saídas; esta tem 1.761
linhas e 528 saídas.

**Limitação:** parte das linhas de saída tem valores que não aparecem entre quem ficou (por exemplo,
satisfação igual a 0), um sinal de registros artificiais. Se forem, a taxa de saída e o custo total
estão inflados, e o desempenho de um modelo pode sair otimista. O
[relatório de qualidade dos dados](03_Qualidade_dos_Dados/Qualidade-dos-Dados.pdf) detalha o problema.

## Como reproduzir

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

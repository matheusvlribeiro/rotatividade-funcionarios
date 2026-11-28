# Rotatividade de Funcionários

Projeto de ciência de dados, do início ao fim, para **prever quais funcionários têm risco de deixar a
empresa** e estimar quanto dinheiro se economiza agindo antes. O trabalho segue o método CRISP-DM.

## Problema de negócio

Cada saída custa recrutamento, treinamento, produtividade e conhecimento, e isso reduz a margem da
empresa. O objetivo é ajudar o RH a diminuir a rotatividade. A entrega planejada é uma página web em
que o RH envia um arquivo `.csv` e o recebe de volta com o risco de saída de cada pessoa.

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

## Andamento

- [x] Entendimento do negócio e planejamento da solução
- [x] Cálculo do baseline e simulação do ROI
- [ ] Qualidade dos dados e análise descritiva
- [ ] Engenharia de variáveis e análise exploratória
- [ ] Seleção de variáveis e preparação dos dados
- [ ] Modelagem e ajuste fino
- [ ] Avaliação e página web

## Conteúdo

| Arquivo | O que tem |
|---|---|
| [Introdução](00_Introducao/Introducao.pdf) | O problema, as etapas e a entrega do projeto |
| [CRISP-DM](01_CRISP/CRISP-DM.pdf) | O método, o problema de negócio e o planejamento da solução |
| [ROI](02_ROI/ROI.pdf) | Métricas de classificação, limiar de decisão e retorno financeiro |
| [Baseline e ROI](scripts/01-baseline_calculo.ipynb) | Notebook com o custo das saídas e os cenários de retorno |

## Dados

[`dataset/hr_attrition.csv`](dataset/hr_attrition.csv) é uma versão balanceada do dataset público e
fictício [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset),
criado por cientistas de dados da IBM. A versão original tem 1.470 linhas e 237 saídas; esta tem 1.761
linhas e 528 saídas.

**Limitação:** parte das linhas de saída tem valores que não aparecem entre quem ficou (por exemplo,
satisfação igual a 0), um sinal de registros artificiais. Isso será examinado na etapa de qualidade dos
dados e deve ser considerado ao interpretar os resultados.

## Como reproduzir

O projeto usa **Python 3.12.0**, indicado no arquivo `.python-version` (lido automaticamente pelo
pyenv). Na pasta do projeto, crie o ambiente virtual e instale as bibliotecas:

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Depois, abra `scripts/01-baseline_calculo.ipynb` no VS Code ou no Jupyter e execute as células.

"""Gera as figuras do README a partir do modelo salvo na aplicação.

Rodar na raiz, no ambiente dos notebooks: python imagens/gerar_figuras.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'aplicacao'))
from pipeline import AttritionModel, validate  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e1e0d9'
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': GRID,
                     'figure.facecolor': 'white', 'savefig.dpi': 170})

raw = pd.read_csv(ROOT / 'dataset' / 'hr_attrition.csv')
y = (raw['Attrition'] == 'Yes').astype(int)
_, test, _, y_test = train_test_split(raw.drop(columns='Attrition'), y, stratify=y,
                                      random_state=42)

# linhas com valores que só aparecem entre quem saiu (mesma regra do notebook)
zero_cols = ['JobLevel', 'EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction',
             'DistanceFromHome', 'JobInvolvement', 'Education', 'WorkLifeBalance']
t = test
clean = ~((t['PerformanceRating'] == 2) | (t['PercentSalaryHike'] == 10)
          | (t[zero_cols] == 0).any(axis=1)
          | (t['YearsAtCompany'] > t['TotalWorkingYears'])
          | (t['YearsInCurrentRole'] > t['YearsAtCompany'])
          | (t['YearsWithCurrManager'] > t['YearsAtCompany'])
          | (t['YearsSinceLastPromotion'] > t['YearsAtCompany'])).values

model = AttritionModel()
business = model.config['business']
results = model.config['test']


def save(fig, name):
    fig.savefig(ROOT / 'imagens' / name, bbox_inches='tight')
    plt.close(fig)


def bare(ax):
    for side in ('top', 'right', 'bottom', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


# 1. resultado no teste
fig, ax = plt.subplots(figsize=(8, 3.8))
x, width = np.arange(2), 0.36
for i, (key, label, color) in enumerate([('all', 'Teste completo', BLUE),
                                         ('clean', 'Sem registros suspeitos', ORANGE)]):
    values = [results[key]['recall'], results[key]['precision']]
    bars = ax.bar(x + (i - 0.5) * (width + 0.02), values, width, color=color, label=label)
    ax.bar_label(bars, labels=[f'{v:.0%}' for v in values], padding=4, color=INK,
                 fontweight='bold')
ax.set_xticks(x, ['Saídas identificadas\n(recall)', 'Alertas corretos\n(precisão)'])
ax.set_yticks([])
ax.set_ylim(0, 0.95)
bare(ax)
ax.legend(frameon=False, ncols=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
save(fig, 'resultado.png')

# 2. o que mais pesa na previsão (contribuições do XGBoost, teste sem suspeitas)
matrix = model.transform(validate(test[clean]))
contrib = model.booster.predict(xgb.DMatrix(matrix), pred_contribs=True)[:, :-1]
weight = pd.Series(np.abs(contrib).mean(axis=0), index=matrix.columns)
names = {
    'TotalSatisfactionScore': 'Satisfação geral', 'OverTime_Yes': 'Hora extra',
    'JobInvolvement': 'Envolvimento com o trabalho', 'JobLevel': 'Nível do cargo',
    'MonthlyIncome': 'Salário mensal', 'Age': 'Idade', 'StockOptionLevel': 'Opções de ações',
    'Income_Age_Ratio': 'Salário em relação à idade', 'CommuteImpact': 'Distância x salário',
    'JobSatisfaction': 'Satisfação com o trabalho',
    'EnvironmentSatisfaction': 'Satisfação com o ambiente',
    'CareerStability': 'Tempo médio por empresa', 'TotalWorkingYears': 'Anos de carreira',
    'LoyaltyRatio': 'Parte da carreira na empresa', 'ManagerTrust': 'Tempo com o gestor atual',
    'YearsAtCompany': 'Anos na empresa', 'MaritalStatus_Single': 'Ser solteiro',
    'RelationshipSatisfaction': 'Satisfação com as relações',
    'YearsWithCurrManager': 'Anos com o gestor', 'YearsInCurrentRole': 'Anos no cargo',
    'WorkLifeBalance': 'Equilíbrio vida e trabalho', 'TrainingTimesLastYear': 'Treinamentos no ano',
}
top = (weight / weight.sum()).nlargest(8)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh([names.get(c, c) for c in top.index], top.values, height=0.62, color=BLUE)
ax.bar_label(bars, labels=[f'{v:.0%}' for v in top.values], padding=5, color=INK)
ax.set_xticks([])
bare(ax)
save(fig, 'fatores.png')

# 3. retorno anual projetado (30% de retenção, US$ 5 mil por ação)
def money(recall, precision):
    found = recall * business['total_leavers']
    gain = 0.30 * found * business['avg_attrition_cost']
    cost = 20_000 + found / precision * 5_000
    return cost / 1e6, (gain - cost) / 1e6


fig, ax = plt.subplots(figsize=(8, 3.8))
scenarios = [money(**results['all']), money(**results['clean'])]
for i, (values, label, color) in enumerate(zip(scenarios,
                                               ['Teste completo', 'Sem registros suspeitos'],
                                               [BLUE, ORANGE])):
    bars = ax.bar(x + (i - 0.5) * (width + 0.02), values, width, color=color, label=label)
    ax.bar_label(bars, labels=[f'US$ {v:.1f} mi'.replace('.', ',') for v in values], padding=4,
                 color=INK, fontweight='bold')
ax.set_xticks(x, ['Investimento em retenção', 'Economia líquida por ano'])
ax.set_yticks([])
ax.set_ylim(0, 3.9)
bare(ax)
ax.legend(frameon=False, ncols=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
save(fig, 'retorno.png')

for label, (cost, net) in zip(['completo', 'sem suspeitas'], scenarios):
    print(f'{label}: investimento {cost:.2f} mi, líquido {net:.2f} mi, ROI {net / cost:.0%}')
print((weight / weight.sum()).nlargest(8).round(3))

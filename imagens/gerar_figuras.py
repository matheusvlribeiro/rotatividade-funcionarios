"""Gera as figuras do README a partir do modelo salvo na aplicação.

Rodar na raiz, no ambiente dos notebooks: python imagens/gerar_figuras.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score, precision_recall_curve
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

# para o peso das variáveis, ficam de fora as linhas com zeros ou inconsistências
zero_cols = ['JobLevel', 'EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction',
             'DistanceFromHome', 'JobInvolvement', 'Education', 'WorkLifeBalance']
t = test
regular = ~((t['PerformanceRating'] == 2) | (t['PercentSalaryHike'] == 10)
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
fig, ax = plt.subplots(figsize=(8, 3.6))
values = [results['all']['recall'], results['all']['precision']]
bars = ax.bar(['Saídas identificadas\n(recall)', 'Alertas corretos\n(precisão)'], values, 0.5,
              color=BLUE)
ax.bar_label(bars, labels=[f'{v:.0%}' for v in values], padding=4, color=INK, fontweight='bold')
ax.set_yticks([])
ax.set_ylim(0, 0.92)
bare(ax)
save(fig, 'resultado.png')

# curva precisão x recall no teste, com o ponto do limite de decisão
proba = model.predict_proba(validate(test))
precision, recall, _ = precision_recall_curve(y_test, proba)
chosen = results['all']
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(recall, precision, color=BLUE, linewidth=2)
ax.axhline(y_test.mean(), color=MUTED, linewidth=1, linestyle='--')
ax.text(0.01, y_test.mean() + 0.025, f'Sorteio: {y_test.mean():.0%}', color=MUTED)
ax.plot(chosen['recall'], chosen['precision'], 'o', color=ORANGE, markersize=10,
        markeredgecolor='white', markeredgewidth=2)
ax.annotate(f"Ponto escolhido\nrecall {chosen['recall']:.0%}, precisão {chosen['precision']:.0%}",
            (chosen['recall'], chosen['precision']), xytext=(-12, -14),
            textcoords='offset points', ha='right', va='top')
ax.set_xlabel('Recall')
ax.set_ylabel('Precisão')
ax.set_xlim(0, 1.01)
ax.set_ylim(0, 1.04)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(color=GRID, linewidth=0.8)
bare(ax)
save(fig, 'curva_pr.png')
print(f'AP no teste: {average_precision_score(y_test, proba):.3f}')

# 2. o que mais pesa na previsão (contribuições do XGBoost)
matrix = model.transform(validate(test[regular]))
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


cost, net = money(**results['all'])
fig, ax = plt.subplots(figsize=(8, 3.6))
bars = ax.bar(['Investimento em retenção', 'Economia líquida por ano'], [cost, net], 0.5, color=BLUE)
ax.bar_label(bars, labels=[f'US$ {v:.1f} mi'.replace('.', ',') for v in (cost, net)], padding=4,
             color=INK, fontweight='bold')
ax.set_yticks([])
ax.set_ylim(0, 3.5)
bare(ax)
save(fig, 'retorno.png')

print(f'investimento {cost:.2f} mi, líquido {net:.2f} mi, ROI {net / cost:.0%}')
print((weight / weight.sum()).nlargest(8).round(3))

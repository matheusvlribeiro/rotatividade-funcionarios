"""Treina o modelo final e grava os arquivos que a aplicação usa.

Repete os passos do notebook e, no fim, confere se a preparação da aplicação
gera as mesmas probabilidades. Rodar no ambiente dos notebooks.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler
from xgboost import XGBClassifier

from pipeline import (CATEGORIES, ID_COLUMN, MODEL_DIR, REQUIRED_COLUMNS, AttritionModel,
                      engineer_features, validate)

ROOT = Path(__file__).parent

SELECTED = ['Age', 'EnvironmentSatisfaction', 'JobInvolvement', 'JobLevel', 'JobSatisfaction',
            'MaritalStatus', 'MonthlyIncome', 'OverTime', 'PerformanceRating',
            'RelationshipSatisfaction', 'StockOptionLevel', 'TotalWorkingYears',
            'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany', 'YearsInCurrentRole',
            'YearsWithCurrManager', 'CareerStability', 'LoyaltyRatio', 'CommuteImpact',
            'ManagerTrust', 'TotalSatisfactionScore', 'OverTimeRisk', 'Income_Age_Ratio']
MIN_MAX = ['Age', 'EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction',
           'LoyaltyRatio', 'ManagerTrust']
ROBUST = [c for c in SELECTED if c not in MIN_MAX and c not in CATEGORIES]

# melhores parâmetros da busca bayesiana
PARAMS = {'n_estimators': 362, 'learning_rate': 0.021604967345105683, 'max_depth': 8,
          'min_child_weight': 1, 'subsample': 0.7768868274010128,
          'colsample_bytree': 0.5263440635233683, 'reg_lambda': 0.07018459846488295,
          'reg_alpha': 0.10693388292068091}

raw = pd.read_csv(ROOT.parent / 'dataset' / 'hr_attrition.csv')
y = (raw['Attrition'] == 'Yes').astype(int)
train_raw, test_raw, y_train, y_test = train_test_split(
    raw.drop(columns='Attrition'), y, stratify=y, random_state=42)

medians = train_raw.groupby('JobLevel')['MonthlyIncome'].median()
train_df = engineer_features(train_raw, medians)[SELECTED]
test_df = engineer_features(test_raw, medians)[SELECTED]

X_train, X_val, y_fit, y_val = train_test_split(
    train_df, y_train, test_size=0.25, stratify=y_train, random_state=42)

robust = RobustScaler().fit(X_train[ROBUST])
min_max = MinMaxScaler().fit(X_train[MIN_MAX])
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore', drop='if_binary')
ohe.fit(X_train[list(CATEGORIES)])


def prepare(df):
    df = df.copy()
    df[ROBUST] = robust.transform(df[ROBUST])
    df[MIN_MAX] = min_max.transform(df[MIN_MAX])
    encoded = pd.DataFrame(ohe.transform(df[list(CATEGORIES)]),
                           columns=ohe.get_feature_names_out(list(CATEGORIES)), index=df.index)
    return pd.concat([df.drop(columns=list(CATEGORIES)), encoded], axis=1)


X_train, X_val, X_test = prepare(X_train), prepare(X_val), prepare(test_df)


def new_model():
    return XGBClassifier(**PARAMS, eval_metric='auc', random_state=42, n_jobs=-1)


# valores para as contas de retorno (base inteira)
leavers = raw[y == 1]
multiplier = leavers['JobLevel'].map(lambda level: 0.4 if level <= 2 else 1.0 if level == 3 else 2.0)
total_leavers = len(leavers)
avg_cost = float((leavers['MonthlyIncome'] * 12 * multiplier).mean())

# limite de decisão: maior economia líquida na validação
val_proba = new_model().fit(X_train, y_fit).predict_proba(X_val)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_val, val_proba)
true_pos = recalls[:-1] * total_leavers
savings = 0.30 * true_pos * avg_cost - (20_000 + true_pos / np.maximum(precisions[:-1], 1e-10) * 5_000)
threshold = float(thresholds[np.argmax(savings)])

# modelo final: treino + validação
model = new_model().fit(pd.concat([X_train, X_val]), pd.concat([y_fit, y_val]))
test_proba = model.predict_proba(X_test)[:, 1]
flagged = test_proba >= threshold

# linhas suspeitas da base (mesma regra do notebook)
zero_cols = ['JobLevel', 'EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction',
             'DistanceFromHome', 'JobInvolvement', 'Education', 'WorkLifeBalance']
t = test_raw
suspicious = ((t['PerformanceRating'] == 2) | (t['PercentSalaryHike'] == 10)
              | (t[zero_cols] == 0).any(axis=1)
              | (t['YearsAtCompany'] > t['TotalWorkingYears'])
              | (t['YearsInCurrentRole'] > t['YearsAtCompany'])
              | (t['YearsWithCurrManager'] > t['YearsAtCompany'])
              | (t['YearsSinceLastPromotion'] > t['YearsAtCompany'])).values


def scores(group):
    real, predicted = y_test.values[group] == 1, flagged[group]
    hits = (real & predicted).sum()
    return {'recall': float(hits / real.sum()), 'precision': float(hits / predicted.sum())}


config = {
    'threshold': threshold,
    'features': list(X_train.columns),
    'median_income_per_level': {str(int(k)): float(v) for k, v in medians.items()},
    'scaling': {
        **{c: [float(a), float(b)] for c, a, b in zip(ROBUST, robust.center_, robust.scale_)},
        # MinMax: x * scale_ + min_  é o mesmo que  (x - data_min) * scale_
        **{c: [float(a), float(1 / b)] for c, a, b in zip(MIN_MAX, min_max.data_min_, min_max.scale_)},
    },
    'business': {'total_leavers': total_leavers, 'avg_attrition_cost': avg_cost},
    'test': {'all': scores(np.ones(len(y_test), bool)), 'clean': scores(~suspicious)},
}

MODEL_DIR.mkdir(exist_ok=True)
model.get_booster().save_model(MODEL_DIR / 'model.json')
(MODEL_DIR / 'preparo.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

# conferência: a aplicação precisa chegar às mesmas probabilidades
app_proba = AttritionModel().predict_proba(validate(test_raw))
difference = float(np.abs(app_proba - test_proba).max())
assert difference < 1e-5, f'aplicação diverge do treino: {difference}'

# arquivo de exemplo: 50 funcionários do teste, só com as colunas usadas
example = test_raw.sample(50, random_state=42)[[ID_COLUMN] + REQUIRED_COLUMNS]
example.to_csv(ROOT / 'exemplo.csv', index=False)

print(f'limite {threshold:.4f} | teste {config["test"]["all"]} | sem suspeitas {config["test"]["clean"]}')
print(f'maior diferença aplicação x treino: {difference:.2e}')

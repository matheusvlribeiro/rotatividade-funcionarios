"""Preparação dos dados e previsão, iguais às do notebook. Usa só pandas e XGBoost.

O modelo e os parâmetros do preparo ficam em JSON: diferente do pickle,
carregar esses arquivos não executa código.
"""
import json
from pathlib import Path

import pandas as pd
import xgboost as xgb

MODEL_DIR = Path(__file__).parent / 'modelo'
ID_COLUMN = 'EmployeeNumber'

# colunas que o modelo usa: (mínimo, máximo) aceitos. Qualquer outra coluna é descartada.
NUMERIC_RANGES = {
    'Age': (16, 100),
    'DistanceFromHome': (0, 1000),
    'EnvironmentSatisfaction': (0, 4),
    'JobInvolvement': (0, 4),
    'JobLevel': (0, 5),
    'JobSatisfaction': (0, 4),
    'MonthlyIncome': (1, 1_000_000),
    'NumCompaniesWorked': (0, 50),
    'PerformanceRating': (1, 4),
    'RelationshipSatisfaction': (0, 4),
    'StockOptionLevel': (0, 3),
    'TotalWorkingYears': (0, 80),
    'TrainingTimesLastYear': (0, 50),
    'WorkLifeBalance': (0, 4),
    'YearsAtCompany': (0, 80),
    'YearsInCurrentRole': (0, 80),
    'YearsWithCurrManager': (0, 80),
}
CATEGORIES = {
    'MaritalStatus': ['Divorced', 'Married', 'Single'],
    'OverTime': ['No', 'Yes'],
}
REQUIRED_COLUMNS = list(NUMERIC_RANGES) + list(CATEGORIES)


class InvalidData(ValueError):
    """Erro de validação, com mensagem que pode ser mostrada ao usuário."""


def validate(df):
    """Confere colunas, tipos e limites. Devolve só as colunas necessárias."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidData(f'Faltam colunas no arquivo: {", ".join(missing)}.')
    if df.empty:
        raise InvalidData('O arquivo não tem nenhuma linha.')

    clean = pd.DataFrame(index=df.index)
    for col, (low, high) in NUMERIC_RANGES.items():
        values = pd.to_numeric(df[col], errors='coerce')
        if not values.between(low, high).all() or (values % 1 != 0).any():
            raise InvalidData(f'A coluna {col} deve ter só números inteiros entre {low} e {high}.')
        clean[col] = values.astype('int64')
    for col, options in CATEGORIES.items():
        if not df[col].isin(options).all():
            raise InvalidData(f'A coluna {col} aceita apenas: {", ".join(options)}.')
        clean[col] = df[col]

    # identificador opcional, só numérico: assim nenhum texto do arquivo volta no download
    if ID_COLUMN in df.columns:
        ids = pd.to_numeric(df[ID_COLUMN], errors='coerce')
        if not ids.between(0, 10**12).all() or (ids % 1 != 0).any():
            raise InvalidData(f'A coluna {ID_COLUMN} deve ter só números inteiros.')
        clean.insert(0, ID_COLUMN, ids.astype('int64'))
    return clean


def engineer_features(df, median_income_per_level):
    """As mesmas features criadas no notebook."""
    df = df.copy()
    df['CareerStability'] = df['TotalWorkingYears'] / (df['NumCompaniesWorked'] + 1)
    df['LoyaltyRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
    df['CommuteImpact'] = df['DistanceFromHome'] / df['MonthlyIncome']
    df['ManagerTrust'] = df['YearsWithCurrManager'] / (df['YearsAtCompany'] + 1)
    df['TotalSatisfactionScore'] = (df['EnvironmentSatisfaction'] + df['JobSatisfaction']
                                    + df['RelationshipSatisfaction'] + df['WorkLifeBalance'])
    df['OverTimeRisk'] = ((df['OverTime'] == 'Yes') & (df['JobInvolvement'] < 3)).astype(int)
    df['Income_Age_Ratio'] = df['MonthlyIncome'] / df['Age']
    return df


class AttritionModel:
    def __init__(self, model_dir=MODEL_DIR):
        self.config = json.loads((model_dir / 'preparo.json').read_text(encoding='utf-8'))
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / 'model.json')
        self.threshold = self.config['threshold']

    def transform(self, df):
        medians = {int(k): v for k, v in self.config['median_income_per_level'].items()}
        df = engineer_features(df, medians)
        # (valor - centro) / escala vale para o RobustScaler e para o MinMaxScaler
        for col, (center, scale) in self.config['scaling'].items():
            df[col] = (df[col] - center) / scale
        for col, options in CATEGORIES.items():
            for option in options:
                df[f'{col}_{option}'] = (df[col] == option).astype(float)
        return df[self.config['features']]

    def predict_proba(self, df):
        """Probabilidade de saída de cada linha de um DataFrame já validado."""
        return self.booster.predict(xgb.DMatrix(self.transform(df)))

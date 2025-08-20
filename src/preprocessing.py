"""Funciones de preprocesamiento para análisis de supervivencia."""
import pandas as pd
import numpy as np

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=True)

def prepare_survival_df(df: pd.DataFrame,
                        signup_col: str = 'signup_date',
                        churn_col: str = 'churn_date',
                        observation_date: str = None) -> pd.DataFrame:
    df = df.copy()
    df[signup_col] = pd.to_datetime(df[signup_col])
    if churn_col in df.columns:
        df[churn_col] = pd.to_datetime(df[churn_col])

    if observation_date is None:
        obs_date = df[[signup_col, churn_col]].stack().max()
    else:
        obs_date = pd.to_datetime(observation_date)

    df['event'] = np.where(df.get(churn_col).notna(), 1, 0)
    df['end_date'] = np.where(df['event'] == 1, df[churn_col], obs_date)
    df['end_date'] = pd.to_datetime(df['end_date'])
    df['duration'] = (df['end_date'] - df[signup_col]).dt.days.clip(lower=0)
    df = df[df['duration'] > 0].copy()
    return df

def encode_categoricals(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype('category')
        dummies = pd.get_dummies(df[c], prefix=c, drop_first=True)
        df = pd.concat([df.drop(columns=[c]), dummies], axis=1)
    return df

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import joblib

def train_coxph(df: pd.DataFrame, duration_col='duration', event_col='event'):
    cph = CoxPHFitter()
    cph.fit(df, duration_col=duration_col, event_col=event_col)
    return cph

def evaluate_cox(cph, df: pd.DataFrame, duration_col='duration', event_col='event'):
    preds = -cph.predict_partial_hazard(df)
    c_index = concordance_index(df[duration_col], preds, df[event_col])
    return {'c_index': c_index}

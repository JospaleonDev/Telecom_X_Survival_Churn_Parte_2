import argparse
import os
import pandas as pd
from src.preprocessing import load_data, prepare_survival_df, encode_categoricals
from src.survival_models import train_coxph, evaluate_cox
import joblib

def main(data_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = load_data(data_path)
    df_p = prepare_survival_df(df)

    cat_cols = [c for c in df_p.columns if df_p[c].dtype == 'object' and c not in ['customer_id']]
    if len(cat_cols) > 0:
        df_p = encode_categoricals(df_p, cat_cols)

    if 'customer_id' in df_p.columns:
        df_p = df_p.drop(columns=['customer_id'])

    cph = train_coxph(df_p)
    evals = evaluate_cox(cph, df_p)
    model_path = os.path.join(out_dir, 'coxph.joblib')
    joblib.dump(cph, model_path)

    print('C-index:', evals['c_index'])
    print('Modelo guardado en', model_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='models')
    args = parser.parse_args()
    main(args.data, args.out)

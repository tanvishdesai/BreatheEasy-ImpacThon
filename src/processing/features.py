# train_model_fixed.py
"""
Train LightGBM corrector with time-based split (walk-forward-like simple approach).
Saves model and features list.
"""
import os
import joblib
import json
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import datetime

def train(input_file=r"C:\Users\DELL\Desktop\hckton\ImpactThon\BreatheEasy\data\processed\aligned_data.parquet", model_output="models/corrector_lgbm.pkl"):
    if not os.path.exists(input_file):
        print("Input not found:", input_file)
        return {"error": f"Input file not found: {input_file}"}
    df = pd.read_parquet(input_file)
    df = df.sort_values('utc_date').reset_index(drop=True)

    target = 'delta'
    # Build features automatically: all numeric columns except target and metadata
    exclude = ['utc_date','location','value','unit','parameter','country','city','delta']
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    print("Using features:", feature_cols)

    X = df[feature_cols]
    y = df[target]

    # Time-based split: last 20% as test
    n = len(df)
    split = int(n*0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    params = {
        'objective':'regression',
        'metric':'mae',
        'learning_rate':0.05,
        'num_leaves':31,
        'verbosity': -1,
        'seed': 42
    }

    callbacks = [
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(period=50)
    ]
    bst = lgb.train(params, train_data, num_boost_round=1000, valid_sets=[valid_data], callbacks=callbacks)
    y_pred = bst.predict(X_test, num_iteration=bst.best_iteration)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    print(f"Test MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "timestamp": datetime.now().isoformat()
    }

    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(bst, model_output)
    joblib.dump(feature_cols, os.path.join(os.path.dirname(model_output), "features.pkl"))

    with open(os.path.join(os.path.dirname(model_output), "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved model and feature list.")
    return metrics

if __name__ == "__main__":
    train()

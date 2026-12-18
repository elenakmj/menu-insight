"""Train and benchmark actual forecasting models using an ordered week split.

Run in the project folder: python train_model.py
Outputs model/order_model.joblib and model/validation_report.json
Note that validation uses held-out weeks 136-145; after comparison the
chosen LightGBM model is retrained on weeks 1-145 for weeks 146-155 use.
"""
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from forecast_core import (ROOT, MODEL_DIR, CATEGORICAL, NUMERICAL,
                           FEATURES, TARGET, load_joined, make_features,
                           score_predictions)


def new_lgbm():
    return LGBMRegressor(
        n_estimators=330, learning_rate=0.055, num_leaves=38,
        min_child_samples=45, colsample_bytree=0.88,
        reg_lambda=2.0, random_state=42, n_jobs=2, verbosity=-1,
    )


def baseline_predictions(train, valid):
    grouped = train.groupby(["center_id", "meal_id"])[TARGET].median()
    by_meal = train.groupby("meal_id")[TARGET].median()
    overall = train[TARGET].median()
    values = [grouped.get((c, m), by_meal.get(m, overall))
              for c, m in zip(valid["center_id"], valid["meal_id"])]
    return np.asarray(values, dtype=float)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_joined("train.csv")
    train = df.loc[df.week <= 135]
    valid = df.loc[df.week.between(136, 145)]
    assert len(train) + len(valid) == len(df)
    print(f"Dataset {len(df):,} rows; train {len(train):,}, validation {len(valid):,}")
    start = time.time()
    X_train = make_features(train)
    X_valid = make_features(valid)
    y_train_log = np.log1p(train[TARGET].to_numpy())
    y_valid = valid[TARGET].to_numpy()
    results = []

    base = baseline_predictions(train, valid)
    results.append({"name": "과거 주문량 중앙값 (기준선)", "train_rows": len(train),
                    **score_predictions(y_valid, base)})
    print('baseline:', results[-1])

    column_mapper = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", StandardScaler(with_mean=False), NUMERICAL),
    ])
    ridge = Pipeline([
        ("encode", column_mapper),
        ("model", Ridge(alpha=30.0, solver="lsqr")),
    ])
    ridge.fit(X_train, y_train_log)
    ridge_pred = np.maximum(0, np.expm1(np.clip(ridge.predict(X_valid), 0, 14)))
    results.append({"name": "Ridge 회귀", "train_rows": len(train),
                    **score_predictions(y_valid, ridge_pred)})
    print('ridge:', results[-1])
    del ridge

    # Random forest takes longer; a fixed subsample enables CPU-only demonstration.
    sample = train.sample(n=min(len(train), 130_000), random_state=42)
    forest = RandomForestRegressor(
        n_estimators=65, max_depth=17, min_samples_leaf=5,
        max_features=0.85, n_jobs=2, random_state=42)
    forest.fit(make_features(sample), np.log1p(sample[TARGET].to_numpy()))
    forest_pred = np.maximum(0, np.expm1(np.clip(forest.predict(X_valid), 0, 14)))
    results.append({"name": "Random Forest 회귀 (13만 건 표본)", "train_rows": len(sample),
                    **score_predictions(y_valid, forest_pred)})
    print('forest:', results[-1])
    del forest

    model = new_lgbm()
    model.fit(X_train, y_train_log,
              categorical_feature=CATEGORICAL)
    prediction = np.maximum(0, np.expm1(np.clip(model.predict(X_valid), 0, 14)))
    results.append({"name": "LightGBM 회귀", "train_rows": len(train),
                    **score_predictions(y_valid, prediction)})
    print('lightgbm:', results[-1])
    print('validation WAPE ranks:', sorted(results, key=lambda v: v['WAPE']))

    # Always deploy LightGBM as a practical fast model; accurately disclose if
    # another benchmark happens to score better for this validation period.
    full_x = make_features(df)
    full_y = np.log1p(df[TARGET].to_numpy())
    production = new_lgbm()
    production.fit(full_x, full_y, categorical_feature=CATEGORICAL)
    joblib.dump(production, MODEL_DIR / "order_model.joblib", compress=3)

    report = {
        "source": "Kaggle Food Demand Forecasting, kannanaikkal",
        "train_weeks": "1–135", "validation_weeks": "136–145",
        "final_model_train_weeks": "1–145", "validation_rows": int(len(valid)),
        "full_training_rows": int(len(df)),
        "methods": results,
        "deployed_model": "LightGBM 회귀",
        "caveat": "검증 기간은 136~145주. 향후 146~155주는 정답 없는 별도 예측 기간입니다.",
        "training_seconds": round(time.time() - start, 1),
    }
    (MODEL_DIR / 'validation_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print('Saved model and report; seconds:',report['training_seconds'])


if __name__ == '__main__':
    main()

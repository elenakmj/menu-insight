"""Shared data preparation and feature engineering for Order Forecast.

No training information or target values leak into forecasting features.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"

CATEGORICAL = [
    "center_id", "meal_id", "city_code", "region_code",
    "center_type_code", "category_code", "cuisine_code",
]
NUMERICAL = [
    "week", "checkout_price", "base_price", "discount_pct",
    "price_ratio", "emailer_for_promotion", "homepage_featured",
    "op_area", "week_sin", "week_cos", "is_discounted",
]
FEATURES = CATEGORICAL + NUMERICAL
TARGET = "num_orders"


def load_joined(filename: str) -> pd.DataFrame:
    """Join original raw Kaggle files; protect against accidental row multiplication."""
    orders = pd.read_csv(DATA_DIR / filename)
    meals = pd.read_csv(DATA_DIR / "meal_info.csv")
    centers = pd.read_csv(DATA_DIR / "fulfilment_center_info.csv")
    return join_tables(orders, meals, centers)


def join_tables(orders: pd.DataFrame, meals: pd.DataFrame, centers: pd.DataFrame) -> pd.DataFrame:
    out = orders.merge(meals, on="meal_id", how="left", validate="many_to_one")
    out = out.merge(centers, on="center_id", how="left", validate="many_to_one")
    return out


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Inputs available from ordering plan; target and unique row ID are excluded."""
    x = df.copy()
    for orig, dest in [("center_type", "center_type_code"),
                       ("category", "category_code"),
                       ("cuisine", "cuisine_code")]:
        # Stable, auditable mapping via sorting the fixed Kaggle reference tables.
        values = pd.read_csv(DATA_DIR / ("meal_info.csv" if orig in ("category", "cuisine") else "fulfilment_center_info.csv"))
        labels = sorted(values[orig].dropna().astype(str).unique().tolist())
        mapping = {label: i for i, label in enumerate(labels)}
        x[dest] = x[orig].astype(str).map(mapping).fillna(-1).astype("int16")

    base = pd.to_numeric(x["base_price"], errors="coerce")
    checkout = pd.to_numeric(x["checkout_price"], errors="coerce")
    safe_base = base.where(base > 0)
    x["discount_pct"] = ((base - checkout) / safe_base).fillna(0).clip(-2, 1)
    x["price_ratio"] = (checkout / safe_base).fillna(1).clip(0, 3)
    x["is_discounted"] = (checkout < base).astype(int)
    # Cycle of approximately 52 weeks is an exploratory seasonality feature,
    # not a claim of known calendar dates (the dataset has week indices only).
    x["week_sin"] = np.sin(2 * np.pi * x["week"] / 52)
    x["week_cos"] = np.cos(2 * np.pi * x["week"] / 52)
    result = x[FEATURES].copy()
    for column in FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.fillna(result.median(numeric_only=True)).fillna(0)


def predict_counts(model, joined_rows: pd.DataFrame) -> np.ndarray:
    """Return nonnegative counts with log-transform inverted."""
    if joined_rows.empty:
        return np.asarray([], dtype=float)
    predicted_log = model.predict(make_features(joined_rows))
    return np.maximum(0.0, np.expm1(np.clip(predicted_log, 0, 14)))


def score_predictions(actual, pred) -> dict:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    error = actual - pred
    return {
        "MAE": round(float(np.mean(np.abs(error))), 2),
        "RMSE": round(float(np.sqrt(np.mean(error ** 2))), 2),
        "WAPE": round(float(100 * np.abs(error).sum() / max(actual.sum(), 1)), 2),
    }

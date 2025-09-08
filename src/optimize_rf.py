#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Task 2 — Optimization Skeleton
Baseline setup for optimization experiments using RandomForestRegressor.
This file will be extended in subsequent commits with optimization,
regularization, and ensemble methods.
"""

import argparse
import json
import os
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

# Project constants
TARGET = "healthRiskScore"
TIME_COL = "datetimeEpoch"
RANDOM_STATE = 42

# ------------------------------
# Helpers
# ------------------------------
def ensure_dirs(paths: List[str]) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TIME_COL not in df.columns:
        raise KeyError(f"Required time column '{TIME_COL}' not found.")
    if TARGET not in df.columns:
        raise KeyError(f"Target column '{TARGET}' not found.")
    return df

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour and cyclical encodings if not already present."""
    out = df.copy()
    dt = pd.to_datetime(out[TIME_COL], unit="s", utc=True)

    if "hour" not in out.columns:
        out["hour"] = dt.dt.hour

    def add_cyclical(col: str, period: int):
        s1, c1 = f"{col}_sin", f"{col}_cos"
        if col in out.columns and s1 not in out.columns and c1 not in out.columns:
            out[s1] = np.sin(2 * np.pi * out[col] / period)
            out[c1] = np.cos(2 * np.pi * out[col] / period)

    if "month" in out.columns:
        add_cyclical("month", 12)
    if "dayOfWeek" in out.columns:
        add_cyclical("dayOfWeek", 7)
    if "hour" in out.columns:
        add_cyclical("hour", 24)
    return out

def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y

def make_pipeline() -> Pipeline:
    imputer = SimpleImputer(strategy="median")
    pre = ColumnTransformer(
        transformers=[("num", imputer, slice(0, None))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline(steps=[("preprocess", pre), ("rf", rf)])

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-9, None))) * 100.0)

def eval_metrics(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    return {
        "rmse": rmse,
        "mape_percent": mape(y_test.values, y_pred),
        "r2": float(r2_score(y_test, y_pred)),
    }

# ------------------------------
# Main
# ------------------------------
def main():
    ap = argparse.ArgumentParser(description="Task 2 — Baseline optimization skeleton")
    ap.add_argument("--data", required=True, type=str, help="Path to dataset CSV")
    ap.add_argument("--outdir", default="artifacts", type=str, help="Output directory")
    ap.add_argument("--cv_splits", default=5, type=int, help="TimeSeriesSplit folds")
    args = ap.parse_args()

    out_reports = os.path.join(args.outdir, "reports")
    out_models = os.path.join(args.outdir, "models")
    ensure_dirs([args.outdir, out_reports, out_models])

    # Load and engineer
    df = load_dataset(args.data)
    df = df.sort_values(TIME_COL)
    df = add_time_features(df)
    X, y = split_xy(df)

    # Encode categoricals if present
    non_num = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_num:
        X = pd.get_dummies(X, columns=non_num, drop_first=True)

    # Pipeline
    pipe = make_pipeline()

    # TimeSeriesSplit baseline
    tscv = TimeSeriesSplit(n_splits=args.cv_splits)
    splits = list(tscv.split(X, y))
    train_idx, test_idx = splits[-1]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = pipe.fit(X_train, y_train)
    metrics = eval_metrics(model, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b1_baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(model, os.path.join(out_models, "t2_b1_baseline_rf.pkl"))

    print("=== Baseline setup complete (no optimization yet) ===")
    print("Metrics:", metrics)

if __name__ == "__main__":
    main()
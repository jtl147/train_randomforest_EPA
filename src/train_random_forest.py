#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# D682 - Task 1
# Author: Jedi Lee
# Student ID: 012594297

"""
Train a RandomForestRegressor to predict `healthRiskScore` from a CSV.

Pipeline:
- Load CSV
- Derive time features from `datetimeEpoch`
- One-hot encode non-numeric columns
- Stratified train/test split via target quantile bins
- Train, evaluate (RMSE, MAPE, R²)
- Save model, metrics, and feature importances

Usage:
  python src/train_random_forest.py --data "D682 Task 1 - Dataset.csv" --outdir artifacts

Outputs:
  artifacts/
    models/random_forest_healthrisk.pkl
    reports/metrics.json
    reports/feature_importances.csv
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# -----------------------------
# Configuration
# -----------------------------
TARGET = "healthRiskScore"
REQUIRED_TIME_COL = "datetimeEpoch"
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 300

# -----------------------------
# I/O
# -----------------------------
def ensure_dirs(paths: List[str]) -> None:
    """Create directories if missing."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load dataset and validate required columns."""
    df = pd.read_csv(csv_path)
    if REQUIRED_TIME_COL not in df.columns:
        raise KeyError(
            f"Missing required time column '{REQUIRED_TIME_COL}'. "
            f"Columns (first 12): {list(df.columns)[:12]}"
        )
    if TARGET not in df.columns:
        raise KeyError(f"Missing target column '{TARGET}'.")
    return df

# -----------------------------
# Time features
# -----------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert `datetimeEpoch` (seconds) to UTC datetime and add complementary
    features only if not already present:
      - hour (0..23)
      - cyclic encodings for month/dayOfWeek/hour: *_sin, *_cos
    """
    out = df.copy()
    dt = pd.to_datetime(out[REQUIRED_TIME_COL], unit="s", utc=True)

    if "hour" not in out.columns:
        out["hour"] = dt.dt.hour

    def add_cyclical(col_name: str, period: int) -> None:
        sin_name, cos_name = f"{col_name}_sin", f"{col_name}_cos"
        if col_name in out.columns and sin_name not in out.columns and cos_name not in out.columns:
            out[sin_name] = np.sin(2 * np.pi * out[col_name] / period)
            out[cos_name] = np.cos(2 * np.pi * out[col_name] / period)

    if "month" in out.columns:
        add_cyclical("month", 12)
    if "dayOfWeek" in out.columns:
        add_cyclical("dayOfWeek", 7)
    if "hour" in out.columns:
        add_cyclical("hour", 24)

    return out

# -----------------------------
# Features / target
# -----------------------------
def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return X (features) and y (target)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y

def select_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return numeric and non-numeric column names."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric_cols, categorical_cols

def one_hot_encode(X: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
    """One-hot encode non-numeric columns (no-op if none)."""
    if not categorical_cols:
        return X
    return pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# -----------------------------
# Split strategy
# -----------------------------
def stratified_train_test_split(
    X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int, n_bins: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratify by quantile bins of the continuous target to keep distributional
    similarity between train and test.
    """
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=bins
    )

# -----------------------------
# Model
# -----------------------------
def build_model(
    n_estimators: int = N_ESTIMATORS, random_state: int = RANDOM_STATE, n_jobs: int = -1
) -> Pipeline:
    """Median imputation + RandomForestRegressor."""
    numeric_imputer = SimpleImputer(strategy="median")
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_imputer, slice(0, None))],  # after OHE, all columns are numeric
        remainder="drop",
        verbose_feature_names_out=False,
    )
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("rf", rf)])

# -----------------------------
# Metrics
# -----------------------------
def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%). Assumes y_true > 0."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Return RMSE, MAPE (%), and R² on the test set."""
    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mape_pct = mape(y_test.values, y_pred)
    r2 = float(r2_score(y_test, y_pred))
    return {"rmse": rmse, "mape_percent": mape_pct, "r2": r2}


def extract_feature_importances(model: Pipeline, feature_names: List[str]) -> pd.DataFrame:
    """Feature importances as a sorted DataFrame."""
    rf = model.named_steps["rf"]
    importances = getattr(rf, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

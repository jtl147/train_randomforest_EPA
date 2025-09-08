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

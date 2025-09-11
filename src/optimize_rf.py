#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Task 2 — B1 Optimization
Includes:
- Baseline RandomForest
- RandomizedSearchCV (broad hyperparameter exploration)
- GridSearchCV (refinement around random search best)
"""

import argparse
import json
import os
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, VotingRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


TARGET = "healthRiskScore"
TIME_COL = "datetimeEpoch"
RANDOM_STATE = 42

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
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
    """Pipeline with imputation and RandomForestRegressor."""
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

def add_result(results_store: list, model_name: str, metrics: dict) -> None:
    """Append a standardized metrics record for later aggregation."""
    rec = {"model": model_name}
    rec.update({k: float(v) for k, v in metrics.items()})
    results_store.append(rec)

# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Task 2 — B1 Baseline + Randomized + GridSearchCV")
    ap.add_argument("--data", required=True, type=str, help="Path to dataset CSV")
    ap.add_argument("--outdir", default="artifacts", type=str, help="Output directory")
    ap.add_argument("--cv_splits", default=5, type=int, help="TimeSeriesSplit folds")
    ap.add_argument("--n_iter", default=50, type=int, help="RandomizedSearch iterations")
    args = ap.parse_args()

    out_reports = os.path.join(args.outdir, "reports")
    out_models = os.path.join(args.outdir, "models")
    ensure_dirs([args.outdir, out_reports, out_models])
    all_results = []

    # -------------------------
    # Data preparation
    # -------------------------
    df = load_dataset(args.data)
    df = df.sort_values(TIME_COL)
    df = add_time_features(df)
    X, y = split_xy(df)

    # Encode categoricals if present
    non_num = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_num:
        X = pd.get_dummies(X, columns=non_num, drop_first=True)

    pipe = make_pipeline()
    tscv = TimeSeriesSplit(n_splits=args.cv_splits)

    # -------------------------
    # Baseline
    # -------------------------
    splits = list(tscv.split(X, y))
    train_idx, test_idx = splits[-1]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    baseline_model = pipe.fit(X_train, y_train)
    baseline_metrics = eval_metrics(baseline_model, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b1_baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(baseline_metrics, f, indent=2)
    joblib.dump(baseline_model, os.path.join(out_models, "t2_b1_baseline_rf.pkl"))
    add_result(all_results, "Baseline_RF", baseline_metrics)


    # -------------------------
    # RandomizedSearchCV
    # -------------------------
    param_dist = {
        "rf__n_estimators": np.arange(100, 1001, 100),
        "rf__max_depth": [None] + list(np.arange(6, 31, 4)),
        "rf__min_samples_split": [2, 5, 10, 20],
        "rf__min_samples_leaf": [1, 2, 4],
        "rf__max_features": ["sqrt", 0.3, 0.5, 0.7],
        "rf__bootstrap": [True, False],
    }

    rand_search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=args.n_iter,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    rand_search.fit(X, y)

    rand_best = rand_search.best_params_
    rand_best_serializable = {k: (int(v) if hasattr(v, "item") else v) for k, v in rand_best.items()}
    with open(os.path.join(out_reports, "t2_b1_random_best_params.json"), "w", encoding="utf-8") as f:
        json.dump(rand_best_serializable, f, indent=2)

    rand_model = rand_search.best_estimator_
    rand_model.fit(X_train, y_train)
    rand_metrics = eval_metrics(rand_model, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b1_random_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rand_metrics, f, indent=2)
    joblib.dump(rand_model, os.path.join(out_models, "t2_b1_random_rf.pkl"))
    add_result(all_results, "RandomizedSearch_RF", rand_metrics)

    # -------------------------
    # GridSearchCV
    # -------------------------
    # Focus only on two key parameters: n_estimators and max_depth
    def around(val, step, low=None, high=None):
        if val is None:
            return [None]
        base = int(val)
        return sorted(set([
            max(low if low is not None else base, base - step),
            base,
            min(high if high is not None else base, base + step),
        ]))

    grid_params = {
        "rf__n_estimators": around(rand_best.get("rf__n_estimators", 300), 100, 100, 500),
        "rf__max_depth": ([None] if rand_best.get("rf__max_depth") is None
                          else around(rand_best["rf__max_depth"], 2, 4, 20)),
    }

    grid_search = GridSearchCV(
        estimator=pipe,
        param_grid=grid_params,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X, y)

    grid_best = grid_search.best_params_
    grid_best_serializable = {k: (int(v) if hasattr(v, "item") else v) for k, v in grid_best.items()}
    with open(os.path.join(out_reports, "t2_b1_grid_best_params.json"), "w", encoding="utf-8") as f:
        json.dump(grid_best_serializable, f, indent=2)

    grid_model = grid_search.best_estimator_
    grid_model.fit(X_train, y_train)
    grid_metrics = eval_metrics(grid_model, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b1_grid_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(grid_metrics, f, indent=2)
    joblib.dump(grid_model, os.path.join(out_models, "t2_b1_grid_rf.pkl"))
    add_result(all_results, "GridSearch_RF", grid_metrics)

    # -------------------------
    # Regularization: max_depth
    # -------------------------
    # Use depth from grid-search if available; otherwise fall back to a safe cap.
    reg_max_depth = grid_best.get("rf__max_depth", 12) if isinstance(grid_best, dict) else 12

    reg1_model = make_pipeline()
    # Set only the regularization knob; keep other defaults
    reg1_model.set_params(rf__max_depth=reg_max_depth)

    reg1_model.fit(X_train, y_train)
    reg1_metrics = eval_metrics(reg1_model, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b2_reg1_maxdepth_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(reg1_metrics, f, indent=2)

    joblib.dump(reg1_model, os.path.join(out_models, "t2_b2_reg1_maxdepth_rf.pkl"))
    add_result(all_results, "Regularized_RF_max_depth", reg1_metrics)

    print("\n=== Regularization #1 (max_depth) ===")
    print(f"max_depth: {reg_max_depth}")
    print("Metrics:", reg1_metrics)

    # -------------------------
    # Regularization #2: min_samples_leaf
    # -------------------------
    # Controls the minimum number of samples required to form a leaf node.
    # Larger values reduce overfitting by preventing very small, high-variance leaves.
    # If previous searches suggested a value, reuse it; otherwise, default to 2.
    if isinstance(grid_best, dict) and "rf__min_samples_leaf" in grid_best:
        reg_min_leaf = int(grid_best["rf__min_samples_leaf"])
    elif isinstance(rand_best, dict) and "rf__min_samples_leaf" in rand_best:
        reg_min_leaf = int(rand_best["rf__min_samples_leaf"])
    else:
        reg_min_leaf = 2

    reg2_model = make_pipeline()
    reg2_model.set_params(rf__min_samples_leaf=reg_min_leaf)

    reg2_model.fit(X_train, y_train)
    reg2_metrics = eval_metrics(reg2_model, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b2_reg2_minleaf_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(reg2_metrics, f, indent=2)

    joblib.dump(reg2_model, os.path.join(out_models, "t2_b2_reg2_minleaf_rf.pkl"))
    add_result(all_results, "Regularized_RF_min_samples_leaf", reg2_metrics)

    print("\n=== Regularization #2 (min_samples_leaf) ===")
    print(f"min_samples_leaf: {reg_min_leaf}")
    print("Metrics:", reg2_metrics)

    # -------------------------
    # Ensemble: VotingRegressor
    # -------------------------
    # Combine diverse models to reduce variance/bias via averaging.
    # Each base model uses the same preprocessing to prevent leakage.

    def build_pipe_with(estimator) -> Pipeline:
        imputer = SimpleImputer(strategy="median")
        pre = ColumnTransformer(
            transformers=[("num", imputer, slice(0, None))],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        return Pipeline(steps=[("preprocess", pre), ("est", estimator)])

    # Base learners with lightweight configurations to keep runtime reasonable
    vr_rf = build_pipe_with(RandomForestRegressor(
        n_estimators=300, max_depth=14, n_jobs=-1, random_state=RANDOM_STATE
    ))
    vr_et = build_pipe_with(ExtraTreesRegressor(
        n_estimators=300, max_depth=14, n_jobs=-1, random_state=RANDOM_STATE
    ))
    vr_gbr = build_pipe_with(GradientBoostingRegressor(
        n_estimators=200, max_depth=3, random_state=RANDOM_STATE
    ))

    voting = VotingRegressor(estimators=[
        ("rf", vr_rf),
        ("et", vr_et),
        ("gbr", vr_gbr),
    ])

    voting.fit(X_train, y_train)
    ens1_metrics = eval_metrics(voting, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b3_ens1_voting_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(ens1_metrics, f, indent=2)

    joblib.dump(voting, os.path.join(out_models, "t2_b3_ens1_voting.pkl"))
    add_result(all_results, "Ensemble_Voting", ens1_metrics)

    print("\n=== Ensemble #1 (VotingRegressor) ===")
    print("Metrics:", ens1_metrics)

    # -------------------------
    # Ensemble: StackingRegressor
    # -------------------------
    # Stack diverse base learners; meta-learner fits on out-of-fold predictions (cv=3).

    def build_pipe_with(estimator) -> Pipeline:
        imputer = SimpleImputer(strategy="median")
        pre = ColumnTransformer(
            transformers=[("num", imputer, slice(0, None))],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        return Pipeline(steps=[("preprocess", pre), ("est", estimator)])

    st_rf = build_pipe_with(RandomForestRegressor(
        n_estimators=300, max_depth=14, n_jobs=-1, random_state=RANDOM_STATE
    ))
    st_et = build_pipe_with(ExtraTreesRegressor(
        n_estimators=300, max_depth=14, n_jobs=-1, random_state=RANDOM_STATE
    ))
    st_gbr = build_pipe_with(GradientBoostingRegressor(
        n_estimators=200, max_depth=3, random_state=RANDOM_STATE
    ))

    stack = StackingRegressor(
        estimators=[("rf", st_rf), ("et", st_et), ("gbr", st_gbr)],
        final_estimator=Ridge(alpha=1.0, random_state=RANDOM_STATE),
        cv=3,
        passthrough=False
    )

    stack.fit(X_train, y_train)
    ens2_metrics = eval_metrics(stack, X_test, y_test)

    with open(os.path.join(out_reports, "t2_b3_ens2_stacking_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(ens2_metrics, f, indent=2)

    joblib.dump(stack, os.path.join(out_models, "t2_b3_ens2_stacking.pkl"))
    add_result(all_results, "Ensemble_Stacking", ens2_metrics)

    print("\n=== Ensemble #2 (StackingRegressor) ===")
    print("Metrics:", ens2_metrics)

    # -------------------------
    # Aggregate metrics for reporting
    # -------------------------
    agg_df = pd.DataFrame(all_results)
    agg_df.to_csv(os.path.join(out_reports, "t2_c1_all_metrics.csv"), index=False)
    with open(os.path.join(out_reports, "t2_c1_all_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # Before/After comparison vs. Baseline_RF
    baseline_row = agg_df.loc[agg_df["model"] == "Baseline_RF"].iloc[0]
    base_rmse = baseline_row["rmse"]
    base_mape = baseline_row["mape_percent"]
    base_r2   = baseline_row["r2"]

    comp = agg_df.copy()
    comp["rmse_delta"] = comp["rmse"] - base_rmse          # negative is better
    comp["mape_delta"] = comp["mape_percent"] - base_mape   # negative is better
    comp["r2_delta"]   = comp["r2"] - base_r2               # positive is better

    comp = comp.sort_values(["rmse", "mape_percent", "r2"], ascending=[True, True, False])
    comp["is_best"] = comp.index == comp.index[0]

    comp.to_csv(os.path.join(out_reports, "t2_c2_comparison.csv"), index=False)
    with open(os.path.join(out_reports, "t2_c2_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comp.to_dict(orient="records"), f, indent=2)

    # -------------------------
    # Console summary
    # -------------------------
    print("=== Baseline metrics ===")
    print(baseline_metrics)
    print("\n=== RandomizedSearchCV ===")
    print("Best params:", rand_best_serializable)
    print("Metrics:", rand_metrics)
    print("\n=== GridSearchCV ===")
    print("Best params:", grid_best_serializable)
    print("Metrics:", grid_metrics)

if __name__ == "__main__":
    main()
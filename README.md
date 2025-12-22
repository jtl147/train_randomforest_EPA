# D682 — Implementing and Testing AI Solutions
## Project README (Decision-Support Focus)

### What this tool is
This repository delivers a **decision-support system** that turns environmental data (air pollutants + weather) into **actionable guidance** that helps decision-makers **reduce health risk**. It does this in two stages:

1) **Model the health risk signal** (Tasks 1–2): build and optimize a predictive model for `healthRiskScore` using a robust, time-aware pipeline.
2) **Operationalize decisions** (Task 4): adapt the optimized model into a **policy-aligned flagger** (Green/Yellow/Red) so supervisors can **choose safer actions** (e.g., adjust schedules, PPE, move work indoors) that are explicitly tied to risk drivers.

The result is a practical tool: you supply recent environmental data; it returns a clear recommendation, the **why** behind it, and artifacts that slot into dashboards and workflows—so teams can act **before** risk spikes, not after.

---

## 1) Repository Contents

```
/data
  ├─ D682 Task 1 - Dataset.csv
  └─ D682 Task 1 - Metadata of dataset.csv

/code
  ├─ train_random_forest.py         # Task 1 baseline training & evaluation (predict healthRiskScore)
  └─ optimize_rf.py                 # Task 2 optimization & model comparison

/docs
  ├─ D682 Task 1 - Case Study.txt
  ├─ D682 Task 1 - Rubric and Instructions.txt
  ├─ D682 Task 2 - Rubric and Instructions.txt
  ├─ D682 Task 3 - Rubric and Instructions.txt
  └─ D682 Task 4 - Rubric and Instructions.txt

/outputs
  ├─ task1/ ...                     # metrics, feature importances, figures (created at run-time)
  └─ task2/ ...                     # CV results, best params, comparison table
```

> Folder names are suggestions; adjust as needed.

---

## 2) Why it improves decisions (short version)

- **Aligns with how decisions are made.** We translate a continuous risk model into **simple flags** linked to existing safety policies (AQI/PM₂.₅, heat, UV). That makes guidance **auditable** and immediately usable.
- **Focuses on prevention.** Rolling/lagged features and time-aware validation anticipate **upcoming** hazards; supervisors can act *before* risky windows, which reduces expected `healthRiskScore` exposure.
- **Shows the “why.”** Each output includes **top drivers** and the **rule path** behind the flag, so leaders can justify actions and refine playbooks.
- **Built for scale.** Lightweight Random Forests and cached features run across many locations/horizons and integrate with GIS, EHS, and scheduling systems.

---

## 3) Environment & Setup

**Python:** 3.10+ recommended

**Core packages:** pandas, numpy, scikit-learn, scipy, matplotlib (optional), joblib (optional)

```bash
python -m venv .venv
source .venv/bin/activate           # (Windows) .venv\Scripts\activate
pip install -U pip
pip install pandas numpy scikit-learn scipy matplotlib joblib
```

---

## 4) Quick Start

### 4.1 Train the baseline model (predict `healthRiskScore`)

```bash
python code/train_random_forest.py   --data "data/D682 Task 1 - Dataset.csv"   --metadata "data/D682 Task 1 - Metadata of dataset.csv"   --target "healthRiskScore"   --outdir "outputs/task1"
```

This script engineers time features, fits a Random Forest, and reports RMSE/MAPE/R²—establishing a reliable risk predictor.

### 4.2 Optimize the model (improve accuracy & robustness)

```bash
python code/optimize_rf.py   --data "data/D682 Task 1 - Dataset.csv"   --target "healthRiskScore"   --outdir "outputs/task2"   --cv "tss"   --n_iter 50
```

Outputs include best hyperparameters, fold metrics, and a model comparison table—raising confidence that risk estimates used in decisions are **calibrated and stable**.

---

## 5) From prediction to action (Task 4 — summary)

- **Target:** convert predictions into **Green/Yellow/Red** daily flags tied to public thresholds.
- **Feature additions:** rolling/lagged exposures; WBGT-lite (from temp, humidity, solar, wind); seasonal/calendar effects.
- **Model:** cost-sensitive `RandomForestClassifier` with probability calibration; emphasis on **high recall for Red**.
- **Validation:** seasonally stratified time-series CV with an untouched final block.
- **Decision outputs:** flag, probability, top drivers, and rule triggers—ready to embed in dashboards.

**Impact on health risk:** by shifting work away from **high-risk windows** (e.g., Unhealthy AQI + low wind; high heat index mid-afternoon; extreme UV), supervisors can **lower cumulative exposure**, which is reflected as fewer high `healthRiskScore` periods over time.

---

## 6) Reproducibility & Monitoring

- **Temporal integrity:** blocked folds ensure no look-ahead.
- **Metrics:** RMSE, MAPE, R² (regression); recall/precision/PR-AUC for classification.
- **Governance:** version thresholds; log inputs, model version, rule path, and overrides.
- **Drift:** track PM₂.₅/heat distribution shifts; schedule seasonal re-trains.

---

## 7) Troubleshooting

- **Schema mismatch:** verify columns against the metadata CSV.
- **Time issues:** ensure `datetimeEpoch` exists and is monotonic (or specify via flags).
- **Imbalance (classification):** enable class weights; review seasonal recall for Red.

---

## 8) License

Educational use within the D682 course context. External standards referenced remain the property of their respective organizations.

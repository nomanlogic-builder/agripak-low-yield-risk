"""AgriPak Farms - low-yield risk prediction, Week 1 pipeline.

Run from the repository root:
    python src/pipeline.py

Steps: load -> clean -> stratified 80/20 split -> baseline Logistic
Regression -> leakage scan. Every output is written to disk so the run is
fully reproducible (fixed seed, no randomness elsewhere).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TEST_SIZE = 0.20
LEAKAGE_THRESHOLD = 0.90

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "crop_data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

TARGET = "low_yield_risk"
CATEGORICAL = ["region", "soil_type", "crop", "weather_condition"]
NUMERIC = ["rainfall_mm", "temperature_c", "days_to_harvest"]
BINARY = ["fertilizer_used", "irrigation_used"]

# Plausibility limits used to catch impossible sensor/entry errors.
VALID_RANGES = {
    "rainfall_mm": (0, 5000),
    "temperature_c": (-30, 60),
    "days_to_harvest": (1, 400),
}


# --------------------------------------------------------------------------
# 1. Load + clean
# --------------------------------------------------------------------------
def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean_df, log). Every decision is counted in `log` and
    documented in the README. Imputation of feature values is NOT done here;
    it lives inside the model pipeline so it is fitted on training data only
    (imputing before the split would leak test-set statistics)."""
    log: dict = {"rows_in": int(len(df))}
    df = df.copy()

    df.columns = [c.strip().lower() for c in df.columns]

    # Text columns: trim whitespace, Title Case, blanks become missing.
    for col in CATEGORICAL:
        df[col] = df[col].astype("string").str.strip().str.title()
        df[col] = df[col].replace("", pd.NA)

    # Numeric columns: coerce bad strings to NaN.
    for col in NUMERIC + BINARY + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rows without a label cannot be used for training or evaluation.
    log["dropped_missing_target"] = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET])

    # Impossible values -> missing (imputed later, inside the model).
    out_of_range = 0
    for col, (lo, hi) in VALID_RANGES.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        out_of_range += int(bad.sum())
        df.loc[bad, col] = np.nan
    log["out_of_range_set_to_missing"] = out_of_range

    # Binary flags and the target must be 0/1.
    for col in BINARY + [TARGET]:
        bad = df[col].notna() & ~df[col].isin([0, 1])
        df.loc[bad, col] = np.nan
    df = df.dropna(subset=[TARGET])

    # Exact duplicates add no information and can leak across the split.
    before = len(df)
    df = df.drop_duplicates()
    log["duplicates_dropped"] = int(before - len(df))

    log["missing_values_remaining"] = {
        k: int(v) for k, v in df.isna().sum().items() if v > 0
    }

    df[TARGET] = df[TARGET].astype(int)
    for col in BINARY:
        df[col] = df[col].astype("Int64")
    for col in CATEGORICAL:
        df[col] = df[col].astype("category")

    log["rows_out"] = int(len(df))
    return df.reset_index(drop=True), log


# --------------------------------------------------------------------------
# 2. Split
# --------------------------------------------------------------------------
def split(df: pd.DataFrame):
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=df[TARGET]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Baseline model
# --------------------------------------------------------------------------
def build_model() -> Pipeline:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    binary = SimpleImputer(strategy="most_frequent")
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("bin", binary, BINARY),
            ("cat", categorical, CATEGORICAL),
        ]
    )
    return Pipeline(
        [("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]
    )


def _features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC + BINARY + CATEGORICAL].copy()
    for col in BINARY:
        X[col] = X[col].astype(float)
    for col in CATEGORICAL:
        X[col] = X[col].astype(object)
    return X


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame):
    model = build_model()
    model.fit(_features(train), train[TARGET])
    pred = model.predict(_features(test))
    metrics = {
        "accuracy": accuracy_score(test[TARGET], pred),
        "precision": precision_score(test[TARGET], pred),
        "recall": recall_score(test[TARGET], pred),
        "f1": f1_score(test[TARGET], pred),
        "majority_class_accuracy": float(1 - test[TARGET].mean()),
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    metrics["train_rows"] = int(len(train))
    metrics["test_rows"] = int(len(test))
    return model, metrics


# --------------------------------------------------------------------------
# 4. Leakage scan
# --------------------------------------------------------------------------
def leakage_scan(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation of every feature with the target.

    Categorical columns are one-hot encoded so each category gets its own
    correlation. A column is flagged if |correlation| > LEAKAGE_THRESHOLD."""
    X = df.drop(columns=[TARGET]).copy()
    for col in BINARY:
        X[col] = X[col].astype(float)
    encoded = pd.get_dummies(X, columns=CATEGORICAL, dtype=float)
    corr = encoded.corrwith(df[TARGET].astype(float))
    rows = []
    for name, value in corr.items():
        parent = next((c for c in CATEGORICAL if name.startswith(c + "_")), name)
        rows.append(
            {
                "feature": parent,
                "column": name,
                "correlation": round(float(value), 4),
                "abs_correlation": round(abs(float(value)), 4),
                "flagged": bool(abs(value) > LEAKAGE_THRESHOLD),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("abs_correlation", ascending=False)
        .reset_index(drop=True)
    )


def extra_integrity_checks(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Second leakage layer: identical feature rows appearing in both splits."""
    cols = NUMERIC + BINARY + CATEGORICAL
    merged = train[cols].astype(str).merge(test[cols].astype(str), how="inner")
    return {"identical_feature_rows_in_train_and_test": int(len(merged))}


def plot_correlations(scan: pd.DataFrame, path: Path) -> None:
    top = scan.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["column"], top["correlation"], color="#2e7d32")
    ax.axvline(LEAKAGE_THRESHOLD, color="red", ls="--", lw=1, label="leakage threshold (0.9)")
    ax.axvline(-LEAKAGE_THRESHOLD, color="red", ls="--", lw=1)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Correlation with low_yield_risk")
    ax.set_title("Feature-target correlation (top 12)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def main() -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df, cleaning_log = clean(load_raw())
    df.to_csv(PROCESSED_DIR / "crop_data_clean.csv", index=False)

    train, test = split(df)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    _, metrics = train_and_evaluate(train, test)

    scan = leakage_scan(df)
    scan.to_csv(REPORTS_DIR / "leakage_report.csv", index=False)
    plot_correlations(scan, REPORTS_DIR / "correlations.png")
    integrity = extra_integrity_checks(train, test)

    summary = {
        "cleaning": cleaning_log,
        "class_balance": {
            "overall_positive_rate": round(float(df[TARGET].mean()), 4),
            "train_positive_rate": round(float(train[TARGET].mean()), 4),
            "test_positive_rate": round(float(test[TARGET].mean()), 4),
        },
        "baseline_metrics": metrics,
        "leakage": {
            "threshold": LEAKAGE_THRESHOLD,
            "flagged_columns": scan.loc[scan["flagged"], "column"].tolist(),
            "strongest_feature": scan.iloc[0][["column", "correlation"]].to_dict(),
            **integrity,
        },
    }
    (REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()

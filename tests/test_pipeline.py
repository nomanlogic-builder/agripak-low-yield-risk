import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline as p  # noqa: E402


def test_clean_keeps_valid_rows_and_dtypes():
    df, log = p.clean(p.load_raw())
    assert log["rows_out"] == len(df) > 0
    assert df[p.TARGET].isin([0, 1]).all()
    assert pd.api.types.is_float_dtype(df["rainfall_mm"])


def test_clean_handles_dirty_input():
    raw = pd.DataFrame(
        {
            "region": [" west ", "North", "North"],
            "soil_type": ["Silt", "Clay", "Clay"],
            "crop": ["Rice", "Rice", "Rice"],
            "rainfall_mm": ["500", "abc", "abc"],
            "temperature_c": [20, 25, 25],
            "fertilizer_used": [1, 0, 0],
            "irrigation_used": [0, 1, 1],
            "weather_condition": ["Sunny", "Rainy", "Rainy"],
            "days_to_harvest": [100, 90, 90],
            "low_yield_risk": [0, 1, 1],
        }
    )
    df, log = p.clean(raw)
    assert log["duplicates_dropped"] == 1
    assert str(df["region"].iloc[0]) == "West"
    assert df["rainfall_mm"].isna().sum() == 1


def test_split_is_reproducible_and_stratified():
    df, _ = p.clean(p.load_raw())
    a_train, a_test = p.split(df)
    b_train, b_test = p.split(df)
    assert a_test.equals(b_test) and a_train.equals(b_train)
    assert abs(len(a_test) / len(df) - p.TEST_SIZE) < 0.001
    assert abs(a_train[p.TARGET].mean() - a_test[p.TARGET].mean()) < 0.002


def test_split_partitions_all_rows():
    df, _ = p.clean(p.load_raw())
    train, test = p.split(df)
    assert len(train) + len(test) == len(df)


def test_leakage_scan_flags_a_planted_leak():
    df, _ = p.clean(p.load_raw())
    df["leaky"] = df[p.TARGET].astype(float)
    p.NUMERIC.append("leaky")
    try:
        scan = p.leakage_scan(df)
    finally:
        p.NUMERIC.remove("leaky")
    assert scan.loc[scan["column"] == "leaky", "flagged"].iloc[0]

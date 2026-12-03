"""Tests for Stage 4 baseline panel and regression helpers."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "04_baseline_replication.py"
SPEC = importlib.util.spec_from_file_location("baseline_replication", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
baseline_replication = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = baseline_replication
SPEC.loader.exec_module(baseline_replication)


def test_weather_lags_join_by_calendar_year_across_gaps():
    panel = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2020, 2021],
        }
    )
    weather = pd.DataFrame(
        {
            "CERT": ["100", "100", "100"],
            "year": [2018, 2019, 2020],
            "gdd_10_30": [8.0, 10.0, 20.0],
            "edd_30_60": [1.0, 2.0, 3.0],
            "precipitation_mm": [100.0, 200.0, 300.0],
            "tmax_mean_c": [20.0, 21.0, 22.0],
        }
    )

    lagged = baseline_replication._add_weather_lags(panel, weather).set_index("year")

    assert lagged.loc[2020, "gdd_10_30_lag1"] == 10.0
    assert lagged.loc[2020, "gdd_10_30_lag2"] == 8.0
    assert lagged.loc[2021, "gdd_10_30_lag1"] == 20.0
    assert lagged.loc[2021, "gdd_10_30_lag2"] == 10.0


def test_regression_predictors_lag_precipitation_with_heat():
    predictors = baseline_replication._regression_predictors((1, 2))

    assert "precipitation_mm_lag1" in predictors
    assert "precipitation_mm_sq_lag1" in predictors
    assert "precipitation_mm_lag2" in predictors
    assert "precipitation_mm_sq_lag2" in predictors
    assert "precipitation_mm" not in predictors


def test_winsorization_uses_one_raw_weather_complete_reference_sample():
    values = pd.Series([0.0, 1.0, 2.0, 3.0, 100.0, 10_000.0])
    reference_sample = pd.Series([True, True, True, True, True, False])

    winsorized = baseline_replication._winsorize(values, reference_sample)
    expected_bounds = values.loc[reference_sample].quantile([0.005, 0.995])
    twice_winsorized = baseline_replication._winsorize(winsorized, reference_sample)

    assert winsorized.iloc[0] == expected_bounds.iloc[0]
    assert winsorized.iloc[-1] == expected_bounds.iloc[1]
    assert winsorized.iloc[-1] != values.iloc[-1]
    assert not np.allclose(winsorized, twice_winsorized)


def test_regression_wrapper_fits_synthetic_bank_year_panel():
    rng = np.random.default_rng(42)
    banks = [f"bank-{index}" for index in range(12)]
    years = np.arange(2000, 2010)
    panel = pd.MultiIndex.from_product([banks, years], names=["CERT", "year"]).to_frame(
        index=False
    )
    panel["gdd_10_30"] = rng.normal(1000, 100, len(panel))
    panel["edd_30_60"] = rng.normal(50, 10, len(panel))
    panel["precipitation_mm"] = rng.normal(900, 100, len(panel))
    panel["gdd_10_30_lag1"] = rng.normal(1000, 100, len(panel))
    panel["edd_30_60_lag1"] = rng.normal(50, 10, len(panel))
    panel["precipitation_mm_lag1"] = rng.normal(900, 100, len(panel))
    panel["gdd_10_30_lag2"] = rng.normal(1000, 100, len(panel))
    panel["edd_30_60_lag2"] = rng.normal(50, 10, len(panel))
    panel["precipitation_mm_lag2"] = rng.normal(900, 100, len(panel))
    panel["nonperforming_rate_bps"] = (
        0.02 * panel["gdd_10_30"]
        - 0.1 * panel["edd_30_60"]
        + rng.normal(0, 1, len(panel))
    )
    panel["weather_complete"] = True
    panel.loc[0, "weather_complete"] = False
    panel = baseline_replication._add_year_spline(panel)

    estimates, observations = baseline_replication._estimate_specification(panel, 5)

    assert observations == len(panel) - 1
    assert {
        "gdd_10_30_lag1",
        "edd_30_60_lag2",
        "precipitation_mm_lag1",
        "precipitation_mm_sq_lag2",
    }.issubset(set(estimates["term"]))
    assert estimates["estimate"].notna().all()
    assert estimates["std_error"].notna().all()

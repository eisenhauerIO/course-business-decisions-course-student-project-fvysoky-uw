"""Focused tests for PRISM aggregation and degree-day calculations."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "03_build_prism_weather.py"
SPEC = importlib.util.spec_from_file_location("prism_weather", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
prism_weather = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prism_weather
SPEC.loader.exec_module(prism_weather)


def test_temperature_profile_uses_double_sine_and_one_degree_bins():
    samples = prism_weather._sample_temperature_chunk(
        np.array([24.0]),
        np.array([10.0]),
        np.array([40.0]),
        np.array([12.0]),
    )
    gdd, edd = prism_weather._degree_days_from_samples(samples)

    assert gdd.shape == (1,)
    assert edd.shape == (1,)
    assert 0 < gdd[0] < 20
    assert edd[0] > 0


def test_degree_day_bins_include_lower_and_exclude_upper_thresholds():
    temperatures = np.array(
        [
            [9.9] * 16
            + [10.9] * 16
            + [29.9] * 16
            + [30.9] * 16
            + [59.9] * 16
            + [60.0] * 16
        ]
    )

    gdd, edd = prism_weather._degree_days_from_samples((temperatures,))

    np.testing.assert_allclose(gdd, [3.5])
    np.testing.assert_allclose(edd, [496 / 96])


def test_seasonal_county_panel_keeps_march_for_alternate_window():
    monthly = pd.DataFrame(
        {
            "fips": ["01001"] * 7 + ["01025"] * 7,
            "year": [2019] * 14,
            "month": list(range(3, 10)) * 2,
            "ag_grid_cells": [2] * 7 + [0] * 7,
            "precipitation_mm": [float(month) for month in range(3, 10)] + [np.nan] * 7,
            "gdd_10_30": [float(month) for month in range(3, 10)] + [np.nan] * 7,
            "edd_30_60": [float(month) for month in range(3, 10)] + [np.nan] * 7,
            "tmax_mean_c": [float(month) for month in range(3, 10)] + [np.nan] * 7,
            "tmax_valid_cell_days": [2] * 7 + [0] * 7,
        }
    )

    seasonal = prism_weather._aggregate_county_seasons(monthly).set_index(
        ["fips", "season"]
    )

    assert seasonal.loc[("01001", "apr_sep"), "precipitation_mm"] == sum(range(4, 10))
    assert seasonal.loc[("01001", "mar_aug"), "precipitation_mm"] == sum(range(3, 9))
    assert seasonal.loc[("01001", "mar_aug"), "gdd_10_30"] == sum(range(3, 9))
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "precipitation_mm"])
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "gdd_10_30"])
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "edd_30_60"])
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "tmax_mean_c"])


def test_seasonal_aggregation_rejects_missing_month_for_agricultural_county():
    monthly = pd.DataFrame(
        {
            "fips": ["01001"] * 5,
            "year": [2019] * 5,
            "month": [4, 5, 6, 8, 9],
            "ag_grid_cells": [1] * 5,
            "precipitation_mm": [10.0] * 5,
            "gdd_10_30": [5.0] * 5,
            "edd_30_60": [1.0] * 5,
            "tmax_mean_c": [20.0] * 5,
            "tmax_valid_cell_days": [1] * 5,
        }
    )

    with pytest.raises(ValueError, match="incomplete months"):
        prism_weather._aggregate_county_seasons(monthly)


def test_bank_weather_uses_gdp_exposure_weights():
    seasonal = pd.DataFrame(
        {
            "fips": ["01001", "01003", "01001", "01003"],
            "year": [2019] * 4,
            "season": ["apr_sep", "apr_sep", "mar_aug", "mar_aug"],
            "precipitation_mm": [100.0, 200.0, 80.0, 160.0],
            "gdd_10_30": [10.0, 30.0, 8.0, 24.0],
            "edd_30_60": [1.0, 3.0, 0.5, 2.5],
            "tmax_mean_c": [20.0, 30.0, 18.0, 28.0],
        }
    )
    weights = pd.DataFrame(
        {
            "CERT": ["123", "123"],
            "year": [2019, 2019],
            "fips": ["01001", "01003"],
            "g_ict": [0.25, 0.75],
        }
    )

    bank = prism_weather._aggregate_bank_weather(seasonal, weights, 2019)
    baseline = bank.loc[bank["season"].eq("apr_sep")].iloc[0]

    assert baseline["precipitation_mm"] == 175.0
    assert baseline["precipitation_mm_sq"] == 30_625.0
    assert baseline["gdd_10_30"] == 25.0


def test_bank_weather_renormalizes_over_valid_weather_counties():
    seasonal = pd.DataFrame(
        {
            "fips": ["01001", "01025", "01001", "01025"],
            "year": [2019] * 4,
            "season": ["apr_sep", "apr_sep", "mar_aug", "mar_aug"],
            "precipitation_mm": [100.0, np.nan, 80.0, np.nan],
            "gdd_10_30": [10.0, np.nan, 8.0, np.nan],
            "edd_30_60": [1.0, np.nan, 0.5, np.nan],
            "tmax_mean_c": [20.0, np.nan, 18.0, np.nan],
        }
    )
    weights = pd.DataFrame(
        {
            "CERT": ["123", "123"],
            "year": [2019, 2019],
            "fips": ["01001", "01025"],
            "g_ict": [0.25, 0.75],
        }
    )

    bank = prism_weather._aggregate_bank_weather(seasonal, weights, 2019)
    baseline = bank.loc[bank["season"].eq("apr_sep")].iloc[0]

    assert baseline["precipitation_mm"] == 100.0
    assert baseline["gdd_10_30"] == 10.0
    assert baseline["edd_30_60"] == 1.0
    assert baseline["tmax_mean_c"] == 20.0
    assert baseline["precipitation_mm_sq"] == 10_000.0


def test_bank_weather_stays_missing_when_all_counties_lack_weather():
    seasonal = pd.DataFrame(
        {
            "fips": ["01025", "01025"],
            "year": [2019, 2019],
            "season": ["apr_sep", "mar_aug"],
            "precipitation_mm": [np.nan, np.nan],
            "gdd_10_30": [np.nan, np.nan],
            "edd_30_60": [np.nan, np.nan],
            "tmax_mean_c": [np.nan, np.nan],
        }
    )
    weights = pd.DataFrame(
        {
            "CERT": ["123"],
            "year": [2019],
            "fips": ["01025"],
            "g_ict": [1.0],
        }
    )

    bank = prism_weather._aggregate_bank_weather(seasonal, weights, 2019)

    assert (
        bank[["precipitation_mm", "gdd_10_30", "edd_30_60", "tmax_mean_c"]]
        .isna()
        .all()
        .all()
    )
    assert bank["precipitation_mm_sq"].isna().all()

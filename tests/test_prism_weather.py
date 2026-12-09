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


def test_temperature_profile_uses_double_sine_half_waves():
    samples = prism_weather._sample_temperature_chunk(
        np.array([30.0]),
        np.array([10.0]),
        np.array([30.0]),
        np.array([10.0]),
    )

    before_sunrise_time = 0.125
    daytime_time = 6.125
    after_maximum_time = 15.125
    expected_before_sunrise = 10 + 20 * (
        0.5 * (1 + np.cos(np.pi * (before_sunrise_time + 9) / 15))
    )
    expected_daytime = 10 + 20 * (0.5 * (1 - np.cos(np.pi * (daytime_time - 6) / 9)))
    expected_after_maximum = 10 + 20 * (
        0.5 * (1 + np.cos(np.pi * (after_maximum_time - 15) / 15))
    )

    np.testing.assert_allclose(samples[0][0, 0], expected_before_sunrise)
    np.testing.assert_allclose(samples[1][0, 0], expected_daytime)
    np.testing.assert_allclose(samples[2][0, 0], expected_after_maximum)


def test_degree_day_bins_cap_gdd_and_edd_at_upper_thresholds():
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

    np.testing.assert_allclose(gdd, [13.5])
    np.testing.assert_allclose(edd, [61 / 6])

    gdd_hot, edd_first_bin = prism_weather._degree_days_from_samples(
        (np.full((1, prism_weather.SAMPLES_PER_DAY), 30.9),)
    )
    np.testing.assert_allclose(gdd_hot, [20.0])
    np.testing.assert_allclose(edd_first_bin, [1.0])


def test_seasonal_county_panel_builds_all_requested_windows_and_keeps_empty_counties():
    monthly = pd.DataFrame(
        {
            "fips": ["01001"] * 12 + ["01025"] * 12,
            "year": [2019] * 24,
            "month": list(range(1, 13)) * 2,
            "ag_grid_cells": [2] * 12 + [0] * 12,
            "precipitation_mm": [float(month) for month in range(1, 13)]
            + [np.nan] * 12,
            "gdd_10_30": [float(month) for month in range(1, 13)] + [np.nan] * 12,
            "edd_30_60": [float(month) for month in range(1, 13)] + [np.nan] * 12,
            "tmax_mean_c": [float(month) for month in range(1, 13)] + [np.nan] * 12,
            "tmax_valid_cell_days": [2] * 12 + [0] * 12,
        }
    )

    seasonal = prism_weather._aggregate_county_seasons(monthly).set_index(
        ["fips", "season"]
    )

    assert seasonal.loc[("01001", "jan_dec"), "precipitation_mm"] == sum(range(1, 13))
    assert seasonal.loc[("01001", "apr_sep"), "precipitation_mm"] == sum(range(4, 10))
    assert seasonal.loc[("01001", "jul_sep"), "precipitation_mm"] == sum(range(7, 10))
    assert seasonal.loc[("01001", "jan_mar"), "gdd_10_30"] == sum(range(1, 4))
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "precipitation_mm"])
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "gdd_10_30"])
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "edd_30_60"])
    assert pd.isna(seasonal.loc[("01025", "apr_sep"), "tmax_mean_c"])


def test_seasonal_aggregation_rejects_missing_month_for_agricultural_county():
    monthly = pd.DataFrame(
        {
            "fips": ["01001"] * 11,
            "year": [2019] * 11,
            "month": [month for month in range(1, 13) if month != 5],
            "ag_grid_cells": [1] * 11,
            "precipitation_mm": [10.0] * 11,
            "gdd_10_30": [5.0] * 11,
            "edd_30_60": [1.0] * 11,
            "tmax_mean_c": [20.0] * 11,
            "tmax_valid_cell_days": [1] * 11,
        }
    )

    with pytest.raises(ValueError, match="incomplete months"):
        prism_weather._aggregate_county_seasons(monthly)


def test_bank_weather_uses_paper_exposure_weights():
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
            "w_ict": [0.25, 0.75],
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
            "w_ict": [0.25, 0.75],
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
            "w_ict": [1.0],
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


def test_load_weights_uses_branch_share_when_paper_weight_is_unavailable(tmp_path):
    weight_path = tmp_path / "weights.parquet"
    pd.DataFrame(
        {
            "CERT": ["123", "123"],
            "year": [2019, 2019],
            "fips": ["1001", "1003"],
            "p_ict": [0.25, 0.75],
            "g_ict": [0.8, 0.2],
        }
    ).to_parquet(weight_path)

    weights = prism_weather._load_weights(weight_path)

    assert weights["fips"].tolist() == ["01001", "01003"]
    assert weights["w_ict"].tolist() == [0.25, 0.75]


def test_load_weights_prefers_paper_weight_over_branch_share(tmp_path):
    weight_path = tmp_path / "weights.parquet"
    pd.DataFrame(
        {
            "CERT": ["123", "123"],
            "year": [2019, 2019],
            "fips": ["01001", "01003"],
            "p_ict": [0.8, 0.2],
            "w_ict": [0.25, 0.75],
        }
    ).to_parquet(weight_path)

    weights = prism_weather._load_weights(weight_path)

    assert weights["w_ict"].tolist() == [0.25, 0.75]

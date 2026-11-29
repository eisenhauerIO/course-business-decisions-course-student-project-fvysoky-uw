"""Focused tests for PRISM aggregation and degree-day calculations."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
            "fips": ["01001"] * 7,
            "year": [2019] * 7,
            "month": list(range(3, 10)),
            "ag_grid_cells": [2] * 7,
            "precipitation_mm": [float(month) for month in range(3, 10)],
            "gdd_10_30": [float(month) for month in range(3, 10)],
            "edd_30_60": [float(month) for month in range(3, 10)],
            "tmax_mean_c": [float(month) for month in range(3, 10)],
            "tmax_valid_cell_days": [2] * 7,
        }
    )

    seasonal = prism_weather._aggregate_county_seasons(monthly).set_index("season")

    assert seasonal.loc["apr_sep", "precipitation_mm"] == sum(range(4, 10))
    assert seasonal.loc["mar_aug", "precipitation_mm"] == sum(range(3, 9))
    assert seasonal.loc["mar_aug", "gdd_10_30"] == sum(range(3, 9))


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

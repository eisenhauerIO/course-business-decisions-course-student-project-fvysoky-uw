"""Tests for Stage 4b exposure joins and aggregation."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "05_extended_replication.py"
SPEC = importlib.util.spec_from_file_location("extended_replication", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
extended_replication = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extended_replication
SPEC.loader.exec_module(extended_replication)


def test_weather_period_uses_calendar_year_not_row_shift():
    panel = pd.DataFrame({"CERT": ["100"], "year": [2020]})
    weather = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2019, 2021],
            "gdd_10_30": [11.0, 99.0],
        }
    )

    lagged = extended_replication._attach_weather_period(panel, weather, 1)
    lead = extended_replication._attach_weather_period(panel, weather, -1)

    assert lagged.loc[0, "gdd_10_30"] == 11.0
    assert lead.loc[0, "gdd_10_30"] == 99.0


def test_county_tmax_square_is_weighted_before_bank_aggregation():
    weights = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2020, 2020],
            "fips": ["01001", "01003"],
            "exposure_weight": [0.25, 0.75],
        }
    )
    county_weather = pd.DataFrame(
        {
            "fips": ["01001", "01003"],
            "year": [2020, 2020],
            "season": ["jan_dec", "jan_dec"],
            "precipitation_mm": [500.0, 1000.0],
            "tmax_mean_c": [10.0, 20.0],
        }
    )

    bank_weather = extended_replication._aggregate_county_weather(
        county_weather, weights
    )

    assert bank_weather.loc[0, "tmax_mean_c"] == 17.5
    assert bank_weather.loc[0, "tmax_squared_mean_c2"] == 325.0
    assert not np.isclose(bank_weather.loc[0, "tmax_squared_mean_c2"], 17.5**2)


def test_county_weather_weights_renormalize_over_observed_counties():
    weights = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2020, 2020],
            "fips": ["01001", "01003"],
            "exposure_weight": [0.25, 0.75],
        }
    )
    county_weather = pd.DataFrame(
        {
            "fips": ["01001", "01003"],
            "year": [2020, 2020],
            "season": ["jan_dec", "jan_dec"],
            "precipitation_mm": [500.0, np.nan],
            "tmax_mean_c": [10.0, np.nan],
        }
    )

    bank_weather = extended_replication._aggregate_county_weather(
        county_weather, weights
    )

    assert bank_weather.loc[0, "tmax_mean_c"] == 10.0
    assert bank_weather.loc[0, "tmax_squared_mean_c2"] == 100.0
    assert bank_weather.loc[0, "precipitation_mm"] == 500.0


def test_figure5_is_skipped_without_the_official_specialization_measure():
    status = extended_replication._skipped_panel_status().set_index("panel")

    assert status.loc["Figure 5", "status"] == "Skipped"
    assert (
        "FDIC agricultural-specialization measure"
        in status.loc["Figure 5", "missing_input"]
    )

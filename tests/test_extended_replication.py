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


def test_climate_hub_state_seasons_follow_the_paper():
    assert extended_replication._county_hub_season("16001") == "jan_dec"
    assert extended_replication._county_hub_season("41001") == "jan_dec"
    assert extended_replication._county_hub_season("04013") == "jan_mar"
    assert extended_replication._county_hub_season("35001") == "jan_mar"
    assert extended_replication._county_hub_season("20001") == "jul_sep"


def test_county_weather_selects_its_climate_hub_season():
    county_weather = pd.DataFrame(
        {
            "fips": ["16001"] * 3 + ["04013"] * 3 + ["20001"] * 3,
            "year": [2020] * 9,
            "season": ["jan_dec", "jan_mar", "jul_sep"] * 3,
            "gdd_10_30": range(9),
        }
    )

    selected = extended_replication._select_climate_hub_weather(county_weather)

    assert selected.set_index("fips")["season"].to_dict() == {
        "16001": "jan_dec",
        "04013": "jan_mar",
        "20001": "jul_sep",
    }


def test_climate_hub_weather_aggregates_with_exposure_weights():
    county_weather = pd.DataFrame(
        {
            "fips": ["53001", "06001", "48001"],
            "year": [2020, 2020, 2020],
            "season": ["jan_dec", "jan_mar", "jul_sep"],
            "gdd_10_30": [100.0, 200.0, 300.0],
            "edd_30_60": [10.0, 20.0, 30.0],
            "precipitation_mm": [500.0, 600.0, 700.0],
            "tmax_mean_c": [10.0, 20.0, 30.0],
        }
    )
    weights = pd.DataFrame(
        {
            "CERT": ["100", "100", "100"],
            "year": [2020, 2020, 2020],
            "fips": ["53001", "06001", "48001"],
            "exposure_weight": [0.2, 0.3, 0.5],
        }
    )

    selected = extended_replication._select_climate_hub_weather(county_weather)
    bank_weather = extended_replication._aggregate_county_weather(
        selected,
        weights,
        group_by_season=False,
        additional_weather_columns=extended_replication.WEATHER_COLUMNS,
    )

    assert bank_weather.loc[0, "gdd_10_30"] == 230.0
    assert bank_weather.loc[0, "tmax_mean_c"] == 23.0
    assert bank_weather.loc[0, "tmax_squared_mean_c2"] == 590.0


def test_exposure_weights_fall_back_to_branch_share_per_county():
    weights = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2020, 2020],
            "fips": ["01001", "01003"],
            "w_ict": [0.4, np.nan],
            "p_ict": [0.6, 0.8],
        }
    )

    resolved = extended_replication._resolve_exposure_weights(weights)

    assert resolved["exposure_weight"].tolist() == [0.4, 0.8]


def test_specialization_terciles_use_average_agricultural_loan_share():
    panel = pd.DataFrame(
        {
            "CERT": [str(bank) for bank in range(6)] * 2,
            "year": [2000] * 6 + [2001] * 6,
            "production_ag_volume": [10, 20, 30, 40, 50, 60] * 2,
            "farmland_ag_volume": [0] * 12,
            "net_loans_volume": [100] * 12,
        }
    )

    groups = extended_replication._specialization_terciles(panel)

    assert groups["specialization_tercile"].tolist() == [
        "Low",
        "Low",
        "Middle",
        "Middle",
        "High",
        "High",
    ]


def test_figure5_scope_discloses_missing_temperature_bins():
    status = extended_replication._skipped_panel_status(
        has_specialization_data=True
    ).set_index("panel")

    assert status.loc["Figure 5", "status"] == (
        "Partial coefficient-based heterogeneity"
    )
    assert (
        "Daily county temperature-bin exposure distributions"
        in status.loc["Figure 5", "missing_input"]
    )

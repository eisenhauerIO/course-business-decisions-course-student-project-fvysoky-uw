"""Tests for Section 6 robustness extensions."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "06_extensions.py"
SPEC = importlib.util.spec_from_file_location("extensions", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
extensions = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extensions
SPEC.loader.exec_module(extensions)


def test_weather_lags_use_exact_calendar_years():
    panel = pd.DataFrame({"CERT": ["100"], "year": [2003]})
    weather = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2001, 2003],
            "gdd_10_30": [7.0, 50.0],
        }
    )

    lagged = extensions._attach_weather_lags(panel, weather)

    assert pd.isna(lagged.loc[0, "gdd_10_30_lag1"])
    assert lagged.loc[0, "gdd_10_30_lag2"] == 7.0


def test_baseline_panel_preserves_weather_lags_from_stage4():
    panel = pd.DataFrame(
        {
            "CERT": ["100"],
            "year": [2003],
            "gdd_10_30": [30.0],
            "edd_30_60": [3.0],
            "precipitation_mm": [300.0],
            "gdd_10_30_lag1": [12.0],
            "edd_30_60_lag1": [2.0],
            "precipitation_mm_lag1": [200.0],
            "gdd_10_30_lag2": [8.0],
            "edd_30_60_lag2": [1.0],
            "precipitation_mm_lag2": [100.0],
        }
    )
    weather = panel[["CERT", "year", *extensions.WEATHER_COLUMNS]]

    model_panel = extensions._model_panel(panel, weather, use_panel_lags=True)

    assert model_panel.loc[0, "gdd_10_30_lag1"] == 12.0
    assert model_panel.loc[0, "gdd_10_30_lag2"] == 8.0


def test_exposure_schemes_weight_county_weather_separately():
    weights = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2001, 2001],
            "fips": ["01001", "01003"],
            "p_ict": [0.25, 0.75],
            "g_ict": [0.75, 0.25],
            "w_ict": [0.5, 0.5],
        }
    )
    county_weather = pd.DataFrame(
        {
            "fips": ["01001", "01003"],
            "year": [2001, 2001],
            "gdd_10_30": [100.0, 300.0],
            "edd_30_60": [10.0, 30.0],
            "precipitation_mm": [500.0, 700.0],
        }
    )

    result = extensions._aggregate_weighted_weather(county_weather, weights)
    gdd = result.set_index("weighting")["gdd_10_30"]

    assert gdd["p_ict"] == 250.0
    assert gdd["g_ict"] == 150.0
    assert gdd["w_ict"] == 200.0


def test_exposure_weights_renormalize_over_weather_observed_counties():
    weights = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2001, 2001],
            "fips": ["01001", "01003"],
            "p_ict": [0.25, 0.75],
            "g_ict": [0.75, 0.25],
            "w_ict": [0.5, 0.5],
        }
    )
    county_weather = pd.DataFrame(
        {
            "fips": ["01001", "01003"],
            "year": [2001, 2001],
            "gdd_10_30": [100.0, np.nan],
            "edd_30_60": [10.0, np.nan],
            "precipitation_mm": [500.0, np.nan],
        }
    )

    result = extensions._aggregate_weighted_weather(county_weather, weights)

    assert result["gdd_10_30"].tolist() == [100.0, 100.0, 100.0]


def test_table2_model5_and_model6_time_control_formulas():
    model5_terms = extensions._model_terms(extensions.SPECIFICATION_LAGS[5])
    model6_terms = extensions._model_terms(extensions.SPECIFICATION_LAGS[6])
    spline_formula = extensions._regression_formula(
        "nonperforming_rate_bps", model5_terms, "natural_cubic_spline"
    )
    year_fe_formula = extensions._regression_formula(
        "nonperforming_rate_bps", model6_terms, "year_fixed_effects"
    )

    assert "gdd_10_30_lag1" in spline_formula
    assert "gdd_10_30_lag2" in spline_formula
    assert "year_spline_3" in spline_formula
    assert "gdd_10_30 +" in year_fe_formula
    assert year_fe_formula.endswith("| CERT + year")
    assert "year_spline" not in year_fe_formula


def test_delinquency_availability_enforces_outcome_start_years():
    panel = pd.DataFrame(
        {
            "year": [2000, 2001],
            "past_due_30_89_rate_bps": [np.nan, 2.0],
            "past_due_90_plus_rate_bps": [1.0, 2.0],
            "nonaccrual_rate_bps": [1.0, 2.0],
            "nonperforming_rate_bps": [1.0, 2.0],
            "delinquent_rate_bps": [np.nan, 2.0],
        }
    )

    extensions._validate_outcome_availability(panel)
    panel.loc[0, "delinquent_rate_bps"] = 1.0

    try:
        extensions._validate_outcome_availability(panel)
    except ValueError as error:
        assert "delinquent" in str(error)
    else:
        raise AssertionError("Pre-2001 delinquency values should be rejected.")


def test_result_export_copies_csvs_only(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "results"
    source.mkdir()
    (source / "table.csv").write_text("estimate\n1\n", encoding="utf-8")
    (source / "figure.png").write_bytes(b"not copied")

    exported = extensions._export_csv_results(source, destination)

    assert [path.name for path in exported] == ["table.csv"]
    assert (destination / "table.csv").read_text(encoding="utf-8") == "estimate\n1\n"
    assert list(destination.iterdir()) == [destination / "table.csv"]

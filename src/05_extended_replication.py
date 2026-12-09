#!/usr/bin/env python3
"""Replicate locally identified Stage 4b robustness and heterogeneity results."""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WEATHER_DIR = PROCESSED_DIR / "prism_weather"
RESULTS_DIR = PROCESSED_DIR / "results"
FIGURES_DIR = PROCESSED_DIR / "figures"
ANALYSIS_PATH = PROCESSED_DIR / "analysis_panel_1990_2019.parquet"
BANK_WEATHER_PATH = WEATHER_DIR / "bank_weather_exposure_1990_2019.parquet"
COUNTY_WEATHER_PATH = WEATHER_DIR / "county_weather_seasonal_1990_2019.parquet"
WEIGHTS_PATH = PROCESSED_DIR / "bank_county_weights_1990_2019.parquet"

SEASONS = ("jan_dec", "jul_sep", "jan_mar")
WEATHER_COLUMNS = ("gdd_10_30", "edd_30_60", "precipitation_mm")
TMAX_COLUMNS = ("precipitation_mm", "tmax_mean_c", "tmax_squared_mean_c2")
SPLINE_COLUMNS = ("year_spline_1", "year_spline_2", "year_spline_3")
REGIONAL_WEATHER_COLUMNS = tuple(dict.fromkeys((*WEATHER_COLUMNS, *TMAX_COLUMNS)))
SPECIFICATION_LAGS = {
    1: (0,),
    2: (1,),
    3: (2,),
    4: (0, 1),
    5: (1, 2),
    6: (0, 1, 2),
}
CONTIGUOUS_STATE_FIPS = {
    "01",
    "04",
    "05",
    "06",
    "08",
    "09",
    "10",
    "12",
    "13",
    "16",
    "17",
    "18",
    "19",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "26",
    "27",
    "28",
    "29",
    "30",
    "31",
    "32",
    "33",
    "34",
    "35",
    "36",
    "37",
    "38",
    "39",
    "40",
    "41",
    "42",
    "44",
    "45",
    "46",
    "47",
    "48",
    "49",
    "50",
    "51",
    "53",
    "54",
    "55",
    "56",
}
CLIMATE_HUB_SEASONS = {
    "16": "jan_dec",
    "41": "jan_dec",
    "53": "jan_dec",
    "04": "jan_mar",
    "06": "jan_mar",
    "32": "jan_mar",
    "35": "jan_mar",
    "49": "jan_mar",
}
TABLE3_PUBLISHED = {
    (1, "edd_30_60"): (0.050, 0.075, ""),
    (1, "gdd_10_30"): (-0.017, 0.024, ""),
    (2, "edd_30_60_lag1"): (-0.032, 0.075, ""),
    (2, "gdd_10_30_lag1"): (0.042, 0.026, ""),
    (3, "edd_30_60_lag2"): (-0.089, 0.073, ""),
    (3, "gdd_10_30_lag2"): (0.067, 0.019, "***"),
    (4, "edd_30_60"): (0.053, 0.075, ""),
    (4, "gdd_10_30"): (-0.016, 0.023, ""),
    (4, "edd_30_60_lag1"): (-0.040, 0.076, ""),
    (4, "gdd_10_30_lag1"): (0.045, 0.025, "*"),
    (5, "edd_30_60_lag1"): (-0.031, 0.073, ""),
    (5, "gdd_10_30_lag1"): (0.046, 0.026, "*"),
    (5, "edd_30_60_lag2"): (-0.073, 0.075, ""),
    (5, "gdd_10_30_lag2"): (0.067, 0.018, "***"),
    (6, "edd_30_60"): (0.044, 0.076, ""),
    (6, "gdd_10_30"): (-0.012, 0.024, ""),
    (6, "edd_30_60_lag1"): (-0.037, 0.073, ""),
    (6, "gdd_10_30_lag1"): (0.049, 0.025, "*"),
    (6, "edd_30_60_lag2"): (-0.073, 0.073, ""),
    (6, "gdd_10_30_lag2"): (0.067, 0.019, "***"),
}
TABLE4_PUBLISHED = {
    (1, "tmax_mean_c"): (-1.934, 4.981, ""),
    (1, "tmax_squared_mean_c2"): (0.020, 0.096, ""),
    (2, "tmax_mean_c_lag1"): (8.167, 6.586, ""),
    (2, "tmax_squared_mean_c2_lag1"): (-0.118, 0.127, ""),
    (3, "tmax_mean_c_lag2"): (10.121, 4.476, "**"),
    (3, "tmax_squared_mean_c2_lag2"): (-0.140, 0.086, ""),
    (4, "tmax_mean_c"): (-4.555, 4.720, ""),
    (4, "tmax_squared_mean_c2"): (0.066, 0.091, ""),
    (4, "tmax_mean_c_lag1"): (9.251, 6.391, ""),
    (4, "tmax_squared_mean_c2_lag1"): (-0.135, 0.124, ""),
    (5, "tmax_mean_c_lag1"): (6.356, 6.351, ""),
    (5, "tmax_squared_mean_c2_lag1"): (-0.083, 0.124, ""),
    (5, "tmax_mean_c_lag2"): (8.742, 4.523, "*"),
    (5, "tmax_squared_mean_c2_lag2"): (-0.115, 0.090, ""),
    (6, "tmax_mean_c"): (-4.226, 4.601, ""),
    (6, "tmax_squared_mean_c2"): (0.062, 0.087, ""),
    (6, "tmax_mean_c_lag1"): (7.337, 6.159, ""),
    (6, "tmax_squared_mean_c2_lag1"): (-0.098, 0.121, ""),
    (6, "tmax_mean_c_lag2"): (8.875, 4.403, "*"),
    (6, "tmax_squared_mean_c2_lag2"): (-0.118, 0.089, ""),
}
TABLE5_REFERENCE = {
    "full_sample": {
        "edd_30_60_lag1": (-0.014, 0.065),
        "gdd_10_30_lag1": (0.017, 0.013),
        "edd_30_60_lag2": (0.001, 0.052),
        "gdd_10_30_lag2": (0.018, 0.010),
    },
    "le_20_counties": {
        "edd_30_60_lag1": (-0.013, 0.065),
        "gdd_10_30_lag1": (0.016, 0.013),
        "edd_30_60_lag2": (0.001, 0.052),
        "gdd_10_30_lag2": (0.017, 0.011),
    },
    "le_5_counties": {
        "edd_30_60_lag1": (-0.010, 0.063),
        "gdd_10_30_lag1": (0.015, 0.013),
        "edd_30_60_lag2": (0.011, 0.054),
        "gdd_10_30_lag2": (0.017, 0.011),
    },
    "le_2_counties": {
        "edd_30_60_lag1": (-0.006, 0.062),
        "gdd_10_30_lag1": (0.018, 0.014),
        "edd_30_60_lag2": (0.020, 0.059),
        "gdd_10_30_lag2": (0.015, 0.012),
    },
    "one_county": {
        "edd_30_60_lag1": (0.027, 0.056),
        "gdd_10_30_lag1": (0.014, 0.013),
        "edd_30_60_lag2": (0.106, 0.071),
        "gdd_10_30_lag2": (0.004, 0.012),
    },
}
TABLE5_PUBLISHED_N = {
    "full_sample": 162_154,
    "le_20_counties": 160_209,
    "le_5_counties": 152_120,
    "le_2_counties": 118_002,
    "one_county": 64_404,
}


def _normalize_cert(values: pd.Series) -> pd.Series:
    cert = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    if cert.isna().any() or cert.eq("").any():
        raise ValueError("Bank CERT contains missing or empty values.")
    return cert


def _validate_unique(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    if frame[keys].isna().any().any():
        raise ValueError(f"{label} has missing values in key columns {keys}.")
    if frame.duplicated(keys).any():
        raise ValueError(f"{label} has duplicate rows for keys {keys}.")


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required_paths = (
        ANALYSIS_PATH,
        BANK_WEATHER_PATH,
        COUNTY_WEATHER_PATH,
        WEIGHTS_PATH,
    )
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Stage 4b inputs: " + ", ".join(str(path) for path in missing)
        )

    panel = pd.read_parquet(ANALYSIS_PATH)
    required_panel = {
        "CERT",
        "year",
        "nonperforming_rate_bps",
        "weather_complete",
        *SPLINE_COLUMNS,
    }
    if required_panel - set(panel.columns):
        raise ValueError(
            f"Analysis panel is missing columns: "
            f"{sorted(required_panel - set(panel.columns))}"
        )
    optional_panel = {
        "production_ag_volume",
        "farmland_ag_volume",
        "net_loans_volume",
    }
    panel = panel.loc[
        :, sorted(required_panel | (optional_panel & set(panel.columns)))
    ].copy()
    panel["CERT"] = _normalize_cert(panel["CERT"])
    panel["year"] = pd.to_numeric(panel["year"], errors="raise").astype("int16")
    _validate_unique(panel, ["CERT", "year"], "Analysis panel")

    bank_weather = pd.read_parquet(BANK_WEATHER_PATH)
    required_weather = {"CERT", "year", "season", *WEATHER_COLUMNS}
    if required_weather - set(bank_weather.columns):
        raise ValueError(
            "Bank weather is missing columns: "
            f"{sorted(required_weather - set(bank_weather.columns))}"
        )
    bank_weather["CERT"] = _normalize_cert(bank_weather["CERT"])
    bank_weather["year"] = pd.to_numeric(bank_weather["year"], errors="raise").astype(
        "int16"
    )
    bank_weather = bank_weather.loc[bank_weather["season"].isin(SEASONS)].copy()
    _validate_unique(bank_weather, ["CERT", "year", "season"], "Seasonal bank weather")

    county_weather = pd.read_parquet(COUNTY_WEATHER_PATH)
    required_county = {
        "fips",
        "year",
        "season",
        "precipitation_mm",
        "gdd_10_30",
        "edd_30_60",
        "tmax_mean_c",
    }
    if required_county - set(county_weather.columns):
        raise ValueError(
            "County weather is missing columns: "
            f"{sorted(required_county - set(county_weather.columns))}"
        )
    county_weather["fips"] = (
        county_weather["fips"].astype("string").str.strip().str.zfill(5)
    )
    county_weather["year"] = pd.to_numeric(
        county_weather["year"], errors="raise"
    ).astype("int16")
    county_weather = county_weather.loc[county_weather["season"].isin(SEASONS)].copy()
    _validate_unique(
        county_weather, ["fips", "year", "season"], "Seasonal county weather"
    )

    weights = pd.read_parquet(WEIGHTS_PATH)
    weights = _resolve_exposure_weights(weights)
    return panel, bank_weather, county_weather, weights


def _county_hub_season(fips: str) -> str:
    state_fips = fips[:2]
    if state_fips not in CONTIGUOUS_STATE_FIPS:
        raise ValueError(f"County FIPS {fips} is not in the contiguous 48 states.")
    return CLIMATE_HUB_SEASONS.get(state_fips, "jul_sep")


def _select_climate_hub_weather(county_weather: pd.DataFrame) -> pd.DataFrame:
    county = county_weather.copy()
    county["hub_season"] = county["fips"].map(_county_hub_season)
    selected = county.loc[county["season"].eq(county["hub_season"])].copy()
    _validate_unique(
        selected, ["fips", "year"], "County weather selected by Climate Hub"
    )
    return selected.drop(columns="hub_season")


def _resolve_exposure_weights(weights: pd.DataFrame) -> pd.DataFrame:
    if "w_ict" not in weights and "p_ict" not in weights:
        raise ValueError("Bank-county weights must contain w_ict or p_ict.")
    columns = ["CERT", "year", "fips"]
    if "w_ict" in weights:
        columns.append("w_ict")
    if "p_ict" in weights:
        columns.append("p_ict")
    resolved = weights.loc[:, columns].copy()
    if "w_ict" in resolved:
        resolved["exposure_weight"] = pd.to_numeric(resolved["w_ict"], errors="raise")
        if "p_ict" in resolved:
            resolved["exposure_weight"] = resolved["exposure_weight"].combine_first(
                pd.to_numeric(resolved["p_ict"], errors="raise")
            )
    else:
        resolved["exposure_weight"] = pd.to_numeric(resolved["p_ict"], errors="raise")
    resolved = resolved.drop(columns=["w_ict", "p_ict"], errors="ignore")
    resolved["CERT"] = _normalize_cert(resolved["CERT"])
    resolved["year"] = pd.to_numeric(resolved["year"], errors="raise").astype("int16")
    resolved["fips"] = resolved["fips"].astype("string").str.strip().str.zfill(5)
    resolved["exposure_weight"] = pd.to_numeric(
        resolved["exposure_weight"], errors="raise"
    )
    if (
        resolved["exposure_weight"].isna().any()
        or resolved["exposure_weight"].lt(0).any()
    ):
        raise ValueError("Bank-county weights contain missing or negative values.")
    _validate_unique(resolved, ["CERT", "year", "fips"], "Bank-county weights")
    return resolved


def _attach_weather_period(
    panel: pd.DataFrame, weather: pd.DataFrame, period: int
) -> pd.DataFrame:
    source = weather.copy()
    source["year"] = source["year"] + period
    return panel.merge(
        source,
        on=["CERT", "year"],
        how="left",
        validate="one_to_one",
    )


def _attach_weather_lags(
    panel: pd.DataFrame, weather: pd.DataFrame, max_lag: int = 2
) -> pd.DataFrame:
    result = panel.copy()
    for lag in range(1, max_lag + 1):
        source = weather.rename(
            columns={
                "year": "source_year",
                **{
                    column: f"{column}_lag{lag}"
                    for column in weather.columns
                    if column not in {"CERT", "year"}
                },
            }
        ).copy()
        source["year"] = source.pop("source_year") + lag
        result = result.merge(
            source,
            on=["CERT", "year"],
            how="left",
            validate="one_to_one",
        )
    return result


def _add_precipitation_squares(
    frame: pd.DataFrame, lags: tuple[int, ...]
) -> pd.DataFrame:
    result = frame.copy()
    for lag in lags:
        suffix = "" if lag == 0 else f"_lag{lag}"
        column = f"precipitation_mm{suffix}"
        result[f"precipitation_mm_sq{suffix}"] = result[column] ** 2
    return result


def _weather_terms(lags: tuple[int, ...]) -> list[str]:
    terms = []
    for lag in lags:
        suffix = "" if lag == 0 else f"_lag{lag}"
        terms.extend(
            [
                f"edd_30_60{suffix}",
                f"gdd_10_30{suffix}",
                f"precipitation_mm{suffix}",
                f"precipitation_mm_sq{suffix}",
            ]
        )
    return terms


def _tmax_terms(lags: tuple[int, ...]) -> list[str]:
    terms = []
    for lag in lags:
        suffix = "" if lag == 0 else f"_lag{lag}"
        terms.extend(
            [
                f"tmax_mean_c{suffix}",
                f"tmax_squared_mean_c2{suffix}",
                f"precipitation_mm{suffix}",
                f"precipitation_mm_sq{suffix}",
            ]
        )
    return terms


def _fit(frame: pd.DataFrame, terms: list[str], result_label: str) -> pd.DataFrame:
    predictors = [*terms, *SPLINE_COLUMNS]
    model_data = frame
    if "weather_complete" in model_data:
        model_data = model_data.loc[
            model_data["weather_complete"].fillna(False).astype(bool)
        ]
    model_data = model_data.dropna(
        subset=["nonperforming_rate_bps", "CERT", "year", *predictors]
    ).copy()
    if model_data.empty:
        raise ValueError(f"{result_label} has no complete observations.")
    model_data["CERT"] = model_data["CERT"].astype("category")
    formula = f"nonperforming_rate_bps ~ {' + '.join(predictors)} | CERT"
    fit = pf.feols(
        formula,
        data=model_data,
        vcov={"CRV1": "CERT + year"},
        fixef_rm="none",
        store_data=False,
    )
    tidy = fit.tidy().copy()
    tidy.index.name = "term"
    tidy = tidy.reset_index().rename(
        columns={
            "Estimate": "estimate",
            "Std. Error": "std_error",
            "t value": "t_statistic",
            "Pr(>|t|)": "p_value",
            "2.5%": "ci_lower",
            "97.5%": "ci_upper",
        }
    )
    tidy["result"] = result_label
    tidy["n"] = len(model_data)
    return tidy


def _aggregate_county_weather(
    county: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    group_by_season: bool = True,
    additional_weather_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    county = county.copy()
    county["tmax_squared_mean_c2"] = county["tmax_mean_c"] ** 2
    weather_columns = list(dict.fromkeys((*TMAX_COLUMNS, *additional_weather_columns)))
    merged = weights.merge(
        county[["fips", "year", *weather_columns]],
        on=["fips", "year"],
        how="left",
        validate="many_to_one",
    )
    valid = merged[weather_columns].notna().all(axis=1)
    merged["observed_weight"] = merged["exposure_weight"].where(valid, 0.0)
    for column in weather_columns:
        merged[f"weighted_{column}"] = merged[column] * merged["observed_weight"]
    group_columns = ["CERT", "year"]
    if group_by_season:
        group_columns.append("season")
        # Uniform-season sensitivity passes one seasonal slice at a time.
        merged["season"] = county["season"].iloc[0]
    bank = merged.groupby(group_columns, as_index=False).agg(
        observed_weight=("observed_weight", "sum"),
        **{
            f"weighted_{column}": (f"weighted_{column}", "sum")
            for column in weather_columns
        },
    )
    for column in weather_columns:
        bank[column] = bank[f"weighted_{column}"] / bank["observed_weight"].replace(
            0, np.nan
        )
    return bank[[*group_columns, *weather_columns]]


def _season_sensitivity(
    panel: pd.DataFrame,
    bank_weather: pd.DataFrame,
    county_weather: pd.DataFrame,
    weights: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    heat_results = []
    tmax_results = []
    for season in SEASONS:
        heat_weather = bank_weather.loc[
            bank_weather["season"].eq(season), ["CERT", "year", *WEATHER_COLUMNS]
        ].copy()
        heat_panel = panel.merge(
            heat_weather, on=["CERT", "year"], how="left", validate="one_to_one"
        )
        heat_panel["weather_complete"] = (
            heat_panel[list(WEATHER_COLUMNS)].notna().all(axis=1)
        )
        heat_panel = _attach_weather_lags(heat_panel, heat_weather)

        county_season = county_weather.loc[county_weather["season"].eq(season)].copy()
        bank_tmax = _aggregate_county_weather(county_season, weights)
        tmax_weather = bank_tmax.drop(columns="observed_weight", errors="ignore")
        tmax_panel = panel.merge(
            tmax_weather.loc[:, ["CERT", "year", *TMAX_COLUMNS]],
            on=["CERT", "year"],
            how="left",
            validate="one_to_one",
        )
        tmax_panel["weather_complete"] = (
            tmax_panel[list(TMAX_COLUMNS)].notna().all(axis=1)
        )
        tmax_panel = _attach_weather_lags(
            tmax_panel, tmax_weather.loc[:, ["CERT", "year", *TMAX_COLUMNS]]
        )

        for model, lags in SPECIFICATION_LAGS.items():
            heat_model = _add_precipitation_squares(heat_panel, lags)
            heat_fit = _fit(
                heat_model,
                _weather_terms(lags),
                f"uniform_{season}_model_{model}",
            )
            heat_fit["season"] = season
            heat_fit["model"] = model
            heat_fit["comparison_scope"] = (
                "Uniform whole-footprint season; not the paper's region-specific mix"
            )
            heat_results.append(heat_fit)

            tmax_model = _add_precipitation_squares(tmax_panel, lags)
            tmax_fit = _fit(
                tmax_model,
                _tmax_terms(lags),
                f"uniform_{season}_tmax_model_{model}",
            )
            tmax_fit["season"] = season
            tmax_fit["model"] = model
            tmax_fit["comparison_scope"] = (
                "Uniform whole-footprint season; not the paper's region-specific mix"
            )
            tmax_results.append(tmax_fit)
    return pd.concat(heat_results, ignore_index=True), pd.concat(
        tmax_results, ignore_index=True
    )


def _published_columns(
    results: pd.DataFrame,
    published: dict[tuple[int, str], tuple[float, float, str]],
) -> pd.DataFrame:
    result = results.copy()
    references = [
        published.get((row.model, row.term), (np.nan, np.nan, ""))
        for row in result.itertuples()
    ]
    result["published_estimate"] = [reference[0] for reference in references]
    result["published_std_error"] = [reference[1] for reference in references]
    result["published_stars"] = [reference[2] for reference in references]
    result["published_n"] = result["model"].map(
        {
            1: 167_141,
            2: 164_632,
            3: 162_154,
            4: 164_632,
            5: 162_154,
            6: 162_154,
        }
    )
    return result


def _climate_hub_table_results(
    panel: pd.DataFrame,
    county_weather: pd.DataFrame,
    weights: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_county_weather = _select_climate_hub_weather(county_weather)
    bank_weather = _aggregate_county_weather(
        selected_county_weather,
        weights,
        group_by_season=False,
        additional_weather_columns=WEATHER_COLUMNS,
    )
    weather_columns = list(REGIONAL_WEATHER_COLUMNS)
    bank_weather["weather_complete"] = bank_weather[weather_columns].notna().all(axis=1)
    heat_panel = panel.merge(
        bank_weather[["CERT", "year", *weather_columns, "weather_complete"]],
        on=["CERT", "year"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_hub"),
    )
    heat_panel["weather_complete"] = heat_panel["weather_complete_hub"].eq(True)
    heat_panel = heat_panel.drop(columns="weather_complete_hub")
    heat_panel = _attach_weather_lags(heat_panel, bank_weather)
    tmax_panel = heat_panel.copy()

    heat_results = []
    tmax_results = []
    for model, lags in SPECIFICATION_LAGS.items():
        heat_model = _add_precipitation_squares(heat_panel, lags)
        heat_fit = _fit(
            heat_model,
            _weather_terms(lags),
            f"table3_model_{model}",
        )
        heat_fit["table"] = "Table 3"
        heat_fit["model"] = model
        heat_fit["season_assignment"] = "USDA Climate Hub county-level seasons"
        heat_results.append(heat_fit)

        tmax_model = _add_precipitation_squares(tmax_panel, lags)
        tmax_fit = _fit(
            tmax_model,
            _tmax_terms(lags),
            f"table4_model_{model}",
        )
        tmax_fit["table"] = "Table 4"
        tmax_fit["model"] = model
        tmax_fit["season_assignment"] = "USDA Climate Hub county-level seasons"
        tmax_results.append(tmax_fit)

    return (
        _published_columns(
            pd.concat(heat_results, ignore_index=True), TABLE3_PUBLISHED
        ),
        _published_columns(
            pd.concat(tmax_results, ignore_index=True), TABLE4_PUBLISHED
        ),
    )


def _table5_results(
    panel: pd.DataFrame, bank_weather: pd.DataFrame, weights: pd.DataFrame
) -> pd.DataFrame:
    county_counts = (
        weights.groupby(["CERT", "year"])["fips"]
        .nunique()
        .groupby("CERT")
        .mean()
        .rename("mean_footprint_counties")
        .reset_index()
    )
    weather = bank_weather.loc[
        bank_weather["season"].eq("jan_dec"), ["CERT", "year", *WEATHER_COLUMNS]
    ].copy()
    model_panel = panel.merge(
        county_counts, on="CERT", how="left", validate="many_to_one"
    ).merge(weather, on=["CERT", "year"], how="left", validate="one_to_one")
    model_panel = _attach_weather_lags(model_panel, weather)
    model_panel = _add_precipitation_squares(model_panel, (1, 2))

    groups = [
        ("full_sample", "Full sample", lambda values: values.notna()),
        ("le_20_counties", "≤20 counties", lambda values: values.le(20)),
        ("le_5_counties", "≤5 counties", lambda values: values.le(5)),
        ("le_2_counties", "≤2 counties", lambda values: values.le(2)),
        ("one_county", "1 county", lambda values: values.eq(1)),
    ]
    heat_terms = [
        "edd_30_60_lag1",
        "gdd_10_30_lag1",
        "edd_30_60_lag2",
        "gdd_10_30_lag2",
    ]
    rows = []
    for group_key, label, selector in groups:
        sample = model_panel.loc[selector(model_panel["mean_footprint_counties"])]
        tidy = _fit(sample, _weather_terms((1, 2)), f"table5_{group_key}")
        tidy = tidy.loc[tidy["term"].isin(heat_terms)].copy()
        tidy["group"] = group_key
        tidy["group_label"] = label
        tidy["published_n"] = TABLE5_PUBLISHED_N[group_key]
        tidy["published_estimate"] = tidy["term"].map(
            lambda term: TABLE5_REFERENCE[group_key][term][0]
        )
        tidy["published_std_error"] = tidy["term"].map(
            lambda term: TABLE5_REFERENCE[group_key][term][1]
        )
        rows.append(tidy)
    return pd.concat(rows, ignore_index=True)


def _figure5_results(panel: pd.DataFrame, bank_weather: pd.DataFrame) -> pd.DataFrame:
    required = {
        "production_ag_volume",
        "farmland_ag_volume",
        "net_loans_volume",
    }
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(
            "Figure 5 requires annual agricultural loans and net loans; "
            f"missing {sorted(missing)}."
        )

    bank_specialization = _specialization_terciles(panel)
    weather = bank_weather.loc[
        bank_weather["season"].eq("jan_dec"), ["CERT", "year", *WEATHER_COLUMNS]
    ].copy()
    model_panel = panel.merge(
        bank_specialization, on="CERT", how="inner", validate="many_to_one"
    )
    model_panel = model_panel.merge(
        weather, on=["CERT", "year"], how="left", validate="one_to_one"
    )
    model_panel["weather_complete"] = (
        model_panel[list(WEATHER_COLUMNS)].notna().all(axis=1)
    )
    model_panel = _attach_weather_lags(model_panel, weather)
    model_panel = _add_precipitation_squares(model_panel, (1, 2))
    terms = [
        "edd_30_60_lag1",
        "gdd_10_30_lag1",
        "edd_30_60_lag2",
        "gdd_10_30_lag2",
        "precipitation_mm_lag1",
        "precipitation_mm_sq_lag1",
        "precipitation_mm_lag2",
        "precipitation_mm_sq_lag2",
    ]

    rows = []
    for tercile in ("Low", "Middle", "High"):
        sample = model_panel.loc[
            model_panel["specialization_tercile"].eq(tercile)
        ].copy()
        result = _fit(sample, terms, f"figure5_specialization_{tercile.lower()}")
        result = result.loc[
            result["term"].isin(
                [
                    "edd_30_60_lag1",
                    "gdd_10_30_lag1",
                    "edd_30_60_lag2",
                    "gdd_10_30_lag2",
                ]
            )
        ].copy()
        result["specialization_tercile"] = tercile
        result["bank_count"] = sample["CERT"].nunique()
        result["mean_ag_specialization"] = sample["ag_specialization"].mean()
        result["comparison_scope"] = (
            "Coefficient heterogeneity; temperature-bin marginal response not available"
        )
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def _specialization_terciles(panel: pd.DataFrame) -> pd.DataFrame:
    annual_specialization = panel.loc[
        panel["net_loans_volume"].gt(0),
        ["CERT", "production_ag_volume", "farmland_ag_volume", "net_loans_volume"],
    ].copy()
    annual_specialization["ag_specialization"] = (
        annual_specialization["production_ag_volume"]
        + annual_specialization["farmland_ag_volume"]
    ) / annual_specialization["net_loans_volume"]
    bank_specialization = (
        annual_specialization.groupby("CERT", as_index=False)["ag_specialization"]
        .mean()
        .dropna()
    )
    ranks = bank_specialization["ag_specialization"].rank(method="first")
    bank_specialization["specialization_tercile"] = pd.qcut(
        ranks, 3, labels=["Low", "Middle", "High"]
    )
    return bank_specialization


def _figure2_results(panel: pd.DataFrame, bank_weather: pd.DataFrame) -> pd.DataFrame:
    weather = bank_weather.loc[
        bank_weather["season"].eq("jan_dec"), ["CERT", "year", *WEATHER_COLUMNS]
    ].copy()
    rows = []
    for period in range(-10, 11):
        model_panel = _attach_weather_period(panel, weather, period)
        model_panel["weather_complete"] = (
            model_panel[list(WEATHER_COLUMNS)].notna().all(axis=1)
        )
        model_panel["precipitation_mm_sq"] = model_panel["precipitation_mm"] ** 2
        tidy = _fit(
            model_panel,
            [
                "edd_30_60",
                "gdd_10_30",
                "precipitation_mm",
                "precipitation_mm_sq",
            ],
            f"figure2_period_{period:+d}",
        )
        tidy = tidy.loc[tidy["term"].isin(["edd_30_60", "gdd_10_30"])].copy()
        tidy["period"] = period
        tidy["period_label"] = (
            f"Lead {abs(period)}"
            if period < 0
            else "Current"
            if period == 0
            else f"Lag {period}"
        )
        tidy["ci90_lower"] = tidy["estimate"] - 1.645 * tidy["std_error"]
        tidy["ci90_upper"] = tidy["estimate"] + 1.645 * tidy["std_error"]
        rows.append(tidy)
    return pd.concat(rows, ignore_index=True)


def _plot_figure2(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for axis, term, title in zip(
        axes,
        ("gdd_10_30", "edd_30_60"),
        ("Growing degree days", "Extreme degree days"),
        strict=True,
    ):
        data = results.loc[results["term"].eq(term)].sort_values("period")
        axis.fill_between(
            data["period"],
            data["ci_lower"],
            data["ci_upper"],
            color="#4c78a8",
            alpha=0.16,
            label="95% CI",
        )
        axis.fill_between(
            data["period"],
            data["ci90_lower"],
            data["ci90_upper"],
            color="#4c78a8",
            alpha=0.28,
            label="90% CI",
        )
        axis.plot(data["period"], data["estimate"], marker="o", color="#174a7e")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.axvline(0, color="grey", linestyle=":", linewidth=0.9)
        axis.set_title(title)
        axis.set_xlabel("Weather period relative to outcome year")
        axis.set_ylabel("Coefficient (basis points per degree day)")
        axis.set_xticks(range(-10, 11, 2))
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Lead/lag degree-day coefficients")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_figure5(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)
    for axis, term, title in zip(
        axes,
        ("gdd_10_30", "edd_30_60"),
        ("Growing degree days", "Extreme degree days"),
        strict=True,
    ):
        for lag, marker in ((1, "o"), (2, "s")):
            data = (
                results.loc[results["term"].eq(f"{term}_lag{lag}")]
                .set_index("specialization_tercile")
                .reindex(["Low", "Middle", "High"])
            )
            x = np.arange(len(data)) + (lag - 1.5) * 0.12
            axis.errorbar(
                x,
                data["estimate"],
                yerr=1.96 * data["std_error"],
                marker=marker,
                linestyle="none",
                capsize=3,
                label=f"Year t-{lag}",
            )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.set_xticks(range(3), ["Low", "Middle", "High"])
        axis.set_xlabel("Agricultural specialization tercile")
        axis.set_ylabel("Coefficient (basis points per degree day)")
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Agricultural specialization: weather coefficients by tercile")
    fig.text(
        0.5,
        0.01,
        "Coefficient heterogeneity only; daily temperature-bin responses are unavailable.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.stem}_",
            suffix=".csv",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        frame.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _skipped_panel_status(has_specialization_data: bool = False) -> pd.DataFrame:
    if has_specialization_data:
        figure5_status = {
            "panel": "Figure 5",
            "status": "Partial coefficient-based heterogeneity",
            "missing_input": "Daily county temperature-bin exposure distributions",
            "reason": (
                "The local RIS inputs contain LNLSNET, allowing the FDIC "
                "agricultural-specialization share to be calculated. The saved "
                "weather data contain seasonal aggregates, not daily temperature "
                "bins needed for the paper's marginal response functions."
            ),
            "available_alternative": (
                "A lagged GDD/EDD coefficient comparison by bank-specialization "
                "tercile is saved; it is not labeled as the paper's response function."
            ),
        }
    else:
        figure5_status = {
            "panel": "Figure 5",
            "status": "Skipped",
            "missing_input": "FDIC annual net-loan denominator (LNLSNET)",
            "reason": (
                "The processed RIS panel does not include annual net loans, so "
                "the FDIC agricultural-specialization share cannot be calculated."
            ),
            "available_alternative": "No specialization proxy is substituted.",
        }
    return pd.DataFrame(
        [
            {
                "panel": "Table 3",
                "status": "Estimated; published N differs",
                "missing_input": "",
                "reason": (
                    "County FIPS prefixes assign Northwest counties to jan_dec, "
                    "Southwest counties to jan_mar, and all other contiguous "
                    "counties to jul_sep before bank aggregation. Local model "
                    "sample counts differ from the published table."
                ),
                "available_alternative": (
                    "Published coefficient, SE, and N comparisons are saved."
                ),
            },
            {
                "panel": "Table 4",
                "status": "Estimated; published N differs",
                "missing_input": "",
                "reason": (
                    "County-level Climate Hub seasons match Table 3. Local model "
                    "sample counts differ from the published table."
                ),
                "available_alternative": (
                    "Published coefficient, SE, and N comparisons are saved."
                ),
            },
            {
                "panel": "Figure 2",
                "status": "Coefficient dynamics only",
                "missing_input": "County-year temperature-bin kernels and permutation draws",
                "reason": (
                    "Only monthly aggregates are stored. The paper's +1 C marginal "
                    "effects require shifted temperature-bin kernels, while its "
                    "permutation bands require randomized-year re-estimation."
                ),
                "available_alternative": (
                    "Lead/lag degree-day coefficient paths and clustered confidence "
                    "intervals are plotted in degree-day units."
                ),
            },
            {
                "panel": "Figure 3",
                "status": "Skipped",
                "missing_input": "County-to-USDA ERS Resource Region crosswalk",
                "reason": (
                    "The figure restricts banks to one ERS Resource Region and "
                    "estimates region-specific effects. No county-to-region "
                    "assignment is present in local inputs."
                ),
                "available_alternative": "None; no region is approximated.",
            },
            figure5_status,
        ]
    )


def main() -> None:
    global ANALYSIS_PATH, BANK_WEATHER_PATH, COUNTY_WEATHER_PATH
    global FIGURES_DIR, RESULTS_DIR, WEIGHTS_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    ANALYSIS_PATH = args.processed_dir / "analysis_panel_1990_2019.parquet"
    BANK_WEATHER_PATH = (
        args.processed_dir / "prism_weather" / "bank_weather_exposure_1990_2019.parquet"
    )
    COUNTY_WEATHER_PATH = (
        args.processed_dir
        / "prism_weather"
        / "county_weather_seasonal_1990_2019.parquet"
    )
    WEIGHTS_PATH = args.processed_dir / "bank_county_weights_1990_2019.parquet"
    RESULTS_DIR = args.results_dir
    FIGURES_DIR = args.figures_dir

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    panel, bank_weather, county_weather, weights = _load_inputs()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    table3, table4 = _climate_hub_table_results(panel, county_weather, weights)
    table3_sensitivity, table4_sensitivity = _season_sensitivity(
        panel, bank_weather, county_weather, weights
    )
    table5 = _table5_results(panel, bank_weather, weights)
    figure2 = _figure2_results(panel, bank_weather)
    has_specialization_data = {
        "production_ag_volume",
        "farmland_ag_volume",
        "net_loans_volume",
    }.issubset(panel.columns)
    figure5 = _figure5_results(panel, bank_weather) if has_specialization_data else None
    status = _skipped_panel_status(has_specialization_data)

    _atomic_csv(table3, RESULTS_DIR / "table3_regional_seasons.csv")
    _atomic_csv(table4, RESULTS_DIR / "table4_tmax_regional_seasons.csv")
    _atomic_csv(
        table3_sensitivity,
        RESULTS_DIR / "season_window_sensitivity.csv",
    )
    _atomic_csv(table4_sensitivity, RESULTS_DIR / "tmax_season_sensitivity.csv")
    _atomic_csv(table5, RESULTS_DIR / "table5_geographic_concentration.csv")
    _atomic_csv(figure2, RESULTS_DIR / "figure2_lead_lag_coefficients.csv")
    _atomic_csv(status, RESULTS_DIR / "extended_replication_scope.csv")
    _plot_figure2(figure2, FIGURES_DIR / "figure2_lead_lag_coefficients.png")
    if figure5 is not None:
        _atomic_csv(
            figure5,
            RESULTS_DIR / "figure5_specialization_coefficients.csv",
        )
        _plot_figure5(figure5, FIGURES_DIR / "figure5_specialization.png")

    for label, results in (("Table 3", table3), ("Table 4", table4)):
        display = results.loc[
            results["published_estimate"].notna(),
            [
                "model",
                "term",
                "estimate",
                "std_error",
                "published_estimate",
                "published_std_error",
                "published_stars",
                "n",
                "published_n",
            ],
        ]
        print(f"\n{label}: published vs. replicated coefficients and SEs")
        print(
            display.to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    table5_display = table5.loc[
        table5["term"].isin(
            [
                "edd_30_60_lag1",
                "gdd_10_30_lag1",
                "edd_30_60_lag2",
                "gdd_10_30_lag2",
            ]
        ),
        [
            "group_label",
            "term",
            "estimate",
            "std_error",
            "published_estimate",
            "published_std_error",
            "n",
            "published_n",
        ],
    ]
    print("\nTable 5: published vs. replicated degree-day coefficients")
    print(
        table5_display.to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    print("\nExtended replication scope")
    print(status[["panel", "status", "missing_input"]].to_string(index=False))
    logging.info(
        "Saved uniform-season sensitivities, Table 5 estimates, the Figure 2 "
        "coefficient diagnostic, regional Tables 3-4, Figure 5 availability, "
        "and panel availability notes under %s",
        RESULTS_DIR,
    )


if __name__ == "__main__":
    main()

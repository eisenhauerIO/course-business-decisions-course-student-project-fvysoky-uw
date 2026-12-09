#!/usr/bin/env python3
"""Estimate robustness extensions to the baseline bank-weather regressions."""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ANALYSIS_PATH = PROCESSED_DIR / "analysis_panel_1990_2019.parquet"
WEIGHTS_PATH = PROCESSED_DIR / "bank_county_weights_1990_2019.parquet"
COUNTY_WEATHER_PATH = (
    PROCESSED_DIR / "prism_weather" / "county_weather_seasonal_1990_2019.parquet"
)
PROCESSED_RESULTS_DIR = PROCESSED_DIR / "results"
TRACKED_RESULTS_DIR = PROJECT_ROOT / "results"

WEATHER_COLUMNS = ("gdd_10_30", "edd_30_60", "precipitation_mm")
SPLINE_COLUMNS = ("year_spline_1", "year_spline_2", "year_spline_3")
LAGGED_WEATHER_COLUMNS = tuple(
    f"{column}_lag{lag}" for column in WEATHER_COLUMNS for lag in (1, 2)
)
WEIGHT_COLUMNS = ("p_ict", "g_ict", "w_ict")
SPECIFICATION_LAGS = {5: (1, 2), 6: (0, 1, 2)}
OUTCOMES = {
    "past_due_30_89": ("past_due_30_89_rate_bps", 2001),
    "past_due_90_plus": ("past_due_90_plus_rate_bps", 1990),
    "nonaccrual": ("nonaccrual_rate_bps", 1990),
    "nonperforming": ("nonperforming_rate_bps", 1990),
    "delinquent": ("delinquent_rate_bps", 2001),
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


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required_paths = (ANALYSIS_PATH, WEIGHTS_PATH, COUNTY_WEATHER_PATH)
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing extension inputs: " + ", ".join(str(path) for path in missing)
        )

    panel = pd.read_parquet(ANALYSIS_PATH)
    required_panel = {
        "CERT",
        "year",
        "weather_complete",
        *WEATHER_COLUMNS,
        *LAGGED_WEATHER_COLUMNS,
        *SPLINE_COLUMNS,
        *(outcome for outcome, _ in OUTCOMES.values()),
    }
    missing_panel = required_panel - set(panel.columns)
    if missing_panel:
        raise ValueError(f"Analysis panel is missing columns: {sorted(missing_panel)}")
    panel_columns = sorted(required_panel)
    panel = panel.loc[:, panel_columns].copy()
    panel["CERT"] = _normalize_cert(panel["CERT"])
    panel["year"] = pd.to_numeric(panel["year"], errors="raise").astype("int16")
    panel["weather_complete"] = panel["weather_complete"].fillna(False).astype(bool)
    _validate_unique(panel, ["CERT", "year"], "Analysis panel")
    _validate_outcome_availability(panel)

    weights = pd.read_parquet(WEIGHTS_PATH)
    required_weights = {"CERT", "year", "fips", *WEIGHT_COLUMNS}
    missing_weights = required_weights - set(weights.columns)
    if missing_weights:
        raise ValueError(
            f"Bank-county weights are missing columns: {sorted(missing_weights)}"
        )
    weights = weights.loc[:, ["CERT", "year", "fips", *WEIGHT_COLUMNS]].copy()
    weights["CERT"] = _normalize_cert(weights["CERT"])
    weights["year"] = pd.to_numeric(weights["year"], errors="raise").astype("int16")
    weights["fips"] = weights["fips"].astype("string").str.strip().str.zfill(5)
    for column in WEIGHT_COLUMNS:
        weights[column] = pd.to_numeric(weights[column], errors="raise")
        if weights[column].isna().any() or weights[column].lt(0).any():
            raise ValueError(f"Exposure weights {column} contain invalid values.")
    _validate_unique(weights, ["CERT", "year", "fips"], "Bank-county weights")
    _validate_weight_sums(weights)

    county_weather = pd.read_parquet(COUNTY_WEATHER_PATH)
    required_county = {"fips", "year", "season", *WEATHER_COLUMNS}
    missing_county = required_county - set(county_weather.columns)
    if missing_county:
        raise ValueError(f"County weather is missing columns: {sorted(missing_county)}")
    county_weather = county_weather.loc[
        county_weather["season"].eq("jan_dec"),
        ["fips", "year", *WEATHER_COLUMNS],
    ].copy()
    county_weather["fips"] = (
        county_weather["fips"].astype("string").str.strip().str.zfill(5)
    )
    county_weather["year"] = pd.to_numeric(
        county_weather["year"], errors="raise"
    ).astype("int16")
    _validate_unique(county_weather, ["fips", "year"], "Jan-Dec county weather")
    return panel, weights, county_weather


def _validate_outcome_availability(panel: pd.DataFrame) -> None:
    for outcome, (column, first_year) in OUTCOMES.items():
        available_early = panel.loc[panel["year"].lt(first_year), column].notna()
        if available_early.any():
            raise ValueError(
                f"{outcome} has non-missing values before {first_year}; "
                "the panel's outcome availability does not match the replication."
            )


def _validate_weight_sums(weights: pd.DataFrame) -> None:
    sums = weights.groupby(["CERT", "year"], sort=False)[list(WEIGHT_COLUMNS)].sum()
    deviations = (sums - 1.0).abs()
    if (deviations > 1e-8).any().any():
        max_deviation = deviations.max().to_dict()
        raise ValueError(
            "Bank-year exposure weights must sum to 1 for p_ict, g_ict, and "
            f"w_ict; maximum deviations: {max_deviation}"
        )


def _model_terms(lags: tuple[int, ...]) -> list[str]:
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


def _model_panel(
    panel: pd.DataFrame, weather: pd.DataFrame, *, use_panel_lags: bool = False
) -> pd.DataFrame:
    drop_columns = {
        "weather_complete",
        *WEATHER_COLUMNS,
        *(f"precipitation_mm_sq{lag}" for lag in ("", "_lag1", "_lag2")),
    }
    if not use_panel_lags:
        drop_columns.update(LAGGED_WEATHER_COLUMNS)
    base = panel.drop(columns=list(drop_columns & set(panel.columns))).copy()
    result = base.merge(
        weather,
        on=["CERT", "year"],
        how="left",
        validate="one_to_one",
    )
    result["weather_complete"] = result[list(WEATHER_COLUMNS)].notna().all(axis=1)
    if not use_panel_lags:
        result = _attach_weather_lags(result, weather)
    return result


def _aggregate_weighted_weather(
    county_weather: pd.DataFrame, weights: pd.DataFrame
) -> pd.DataFrame:
    weight_long = weights.melt(
        id_vars=["CERT", "year", "fips"],
        value_vars=list(WEIGHT_COLUMNS),
        var_name="weighting",
        value_name="exposure_weight",
    )
    merged = weight_long.merge(
        county_weather,
        on=["fips", "year"],
        how="left",
        validate="many_to_one",
    )
    observed = merged[list(WEATHER_COLUMNS)].notna().all(axis=1)
    merged["observed_weight"] = merged["exposure_weight"].where(observed, 0.0)
    for column in WEATHER_COLUMNS:
        merged[f"weighted_{column}"] = merged[column] * merged["observed_weight"]
    group_columns = ["CERT", "year", "weighting"]
    aggregations = {
        "observed_weight": ("observed_weight", "sum"),
        **{
            f"weighted_{column}": (f"weighted_{column}", "sum")
            for column in WEATHER_COLUMNS
        },
    }
    bank_weather = merged.groupby(group_columns, as_index=False).agg(**aggregations)
    for column in WEATHER_COLUMNS:
        bank_weather[column] = bank_weather[f"weighted_{column}"].div(
            bank_weather["observed_weight"].replace(0, np.nan)
        )
    result_columns = [*group_columns, *WEATHER_COLUMNS]
    result = bank_weather.loc[:, result_columns]
    _validate_unique(
        result, ["CERT", "year", "weighting"], "Weighted bank-year weather"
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


def _regression_formula(outcome: str, terms: list[str], time_controls: str) -> str:
    predictors = [*terms]
    if time_controls == "natural_cubic_spline":
        predictors.extend(SPLINE_COLUMNS)
        fixed_effects = "CERT"
    elif time_controls == "year_fixed_effects":
        fixed_effects = "CERT + year"
    else:
        raise ValueError(f"Unsupported time controls: {time_controls}")
    return f"{outcome} ~ {' + '.join(predictors)} | {fixed_effects}"


def _fit_model(
    frame: pd.DataFrame,
    *,
    outcome: str,
    model_number: int,
    time_controls: str = "natural_cubic_spline",
    weighting: str = "w_ict",
    minimum_year: int | None = None,
    solver: str = "scipy.linalg.solve",
) -> pd.DataFrame:
    if model_number not in SPECIFICATION_LAGS:
        raise ValueError(f"Unsupported baseline specification: {model_number}")
    model_data = frame.loc[frame["weather_complete"]].copy()
    if minimum_year is not None:
        model_data = model_data.loc[model_data["year"].ge(minimum_year)].copy()
    lags = SPECIFICATION_LAGS[model_number]
    model_data = _add_precipitation_squares(model_data, lags)
    terms = _model_terms(lags)
    predictors = [*terms]
    if time_controls == "natural_cubic_spline":
        predictors.extend(SPLINE_COLUMNS)
    model_data = model_data.dropna(subset=["CERT", "year", outcome, *predictors]).copy()
    if model_data.empty:
        raise ValueError(
            f"No complete observations for {outcome}, model {model_number}, "
            f"time controls {time_controls}, weighting {weighting}."
        )

    model_data["CERT"] = model_data["CERT"].astype("category")
    formula = _regression_formula(outcome, terms, time_controls)
    fit = pf.feols(
        formula,
        data=model_data,
        vcov={"CRV1": "CERT + year"},
        fixef_rm="none",
        store_data=False,
        solver=solver,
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
    tidy["model"] = model_number
    tidy["outcome"] = outcome
    tidy["time_controls"] = time_controls
    tidy["weighting"] = weighting
    tidy["minimum_year"] = minimum_year
    tidy["n"] = len(model_data)
    return tidy


def _extension_a(panel: pd.DataFrame) -> pd.DataFrame:
    weather = panel.loc[:, ["CERT", "year", *WEATHER_COLUMNS]].copy()
    model_panel = _model_panel(panel, weather, use_panel_lags=True)
    results = []
    for model_number in SPECIFICATION_LAGS:
        for time_controls in ("natural_cubic_spline", "year_fixed_effects"):
            result = _fit_model(
                model_panel,
                outcome="nonperforming_rate_bps",
                model_number=model_number,
                time_controls=time_controls,
            )
            results.append(result)
    return pd.concat(results, ignore_index=True)


def _extension_b(
    panel: pd.DataFrame,
    weights: pd.DataFrame,
    county_weather: pd.DataFrame,
) -> pd.DataFrame:
    weighted_weather = _aggregate_weighted_weather(county_weather, weights)
    results = []
    for weighting in WEIGHT_COLUMNS:
        weather = weighted_weather.loc[
            weighted_weather["weighting"].eq(weighting),
            ["CERT", "year", *WEATHER_COLUMNS],
        ].copy()
        model_panel = _model_panel(panel, weather)
        for model_number in SPECIFICATION_LAGS:
            results.append(
                _fit_model(
                    model_panel,
                    outcome="nonperforming_rate_bps",
                    model_number=model_number,
                    weighting=weighting,
                )
            )
    return pd.concat(results, ignore_index=True)


def _extension_c(panel: pd.DataFrame) -> pd.DataFrame:
    weather = panel.loc[:, ["CERT", "year", *WEATHER_COLUMNS]].copy()
    model_panel = _model_panel(panel, weather, use_panel_lags=True)
    results = []
    for outcome_label, (outcome, first_year) in OUTCOMES.items():
        result = _fit_model(
            model_panel,
            outcome=outcome,
            model_number=5,
            minimum_year=first_year,
        )
        result["outcome_label"] = outcome_label
        results.append(result)
    return pd.concat(results, ignore_index=True)


def _attach_future_weather(
    panel: pd.DataFrame, weather: pd.DataFrame, max_lead: int = 2
) -> pd.DataFrame:
    result = panel.copy()
    for lead in range(1, max_lead + 1):
        source = weather.rename(
            columns={
                "year": "source_year",
                **{
                    column: f"{column}_lead{lead}"
                    for column in weather.columns
                    if column not in {"CERT", "year"}
                },
            }
        ).copy()
        source["year"] = source.pop("source_year") - lead
        result = result.merge(
            source,
            on=["CERT", "year"],
            how="left",
            validate="one_to_one",
        )
    return result


def _model5_sample(panel: pd.DataFrame) -> pd.DataFrame:
    sample = _add_precipitation_squares(panel, SPECIFICATION_LAGS[5])
    required = [
        "nonperforming_rate_bps",
        "CERT",
        "year",
        *_model_terms(SPECIFICATION_LAGS[5]),
        *SPLINE_COLUMNS,
    ]
    return (
        sample.loc[sample["weather_complete"].fillna(False)]
        .dropna(subset=required)
        .copy()
    )


def _extension_d_validity(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    heat_terms = {
        f"{weather}_lag{lag}"
        for weather in ("edd_30_60", "gdd_10_30")
        for lag in (1, 2)
    }
    results = []

    next_year = panel.loc[:, ["CERT", "year"]].copy()
    next_year["year"] -= 1
    next_year["present_next_year"] = True
    attrition_panel = panel.merge(
        next_year, on=["CERT", "year"], how="left", validate="one_to_one"
    )
    last_year = int(panel["year"].max())
    attrition_panel["exits_next_year_pp"] = np.where(
        attrition_panel["year"].lt(last_year),
        attrition_panel["present_next_year"].isna().astype(float) * 100,
        np.nan,
    )
    attrition_fit = _fit_model(
        attrition_panel,
        outcome="exits_next_year_pp",
        model_number=5,
    )
    validity_columns = [
        "check",
        "period",
        "term",
        "estimate",
        "std_error",
        "p_value",
        "outcome_units",
        "n",
    ]

    def validity_rows(
        estimates: pd.DataFrame,
        *,
        check: str,
        period: str,
        outcome_units: str,
    ) -> pd.DataFrame:
        rows = estimates.loc[estimates["term"].isin(heat_terms)].copy()
        rows["check"] = check
        rows["period"] = period
        rows["outcome_units"] = outcome_units
        return rows.loc[:, validity_columns]

    results.append(
        validity_rows(
            attrition_fit,
            check="Observed analysis-panel exit",
            period=f"Full sample; t < {last_year}",
            outcome_units="percentage points (100 x exit indicator)",
        )
    )

    pre_2001_exists = panel["year"].lt(2001).any()
    split_year = 2001 if pre_2001_exists else int(np.ceil(panel["year"].median()))
    first_year = int(panel["year"].min())
    final_year = int(panel["year"].max())
    period_labels = (
        (
            f"Pre-ARPA ({first_year}-{split_year - 1})",
            f"Post-ARPA ({split_year}-{final_year})",
        )
        if pre_2001_exists
        else (
            f"Pre-median ({first_year}-{split_year - 1})",
            f"Post-median ({split_year}-{final_year})",
        )
    )
    split_samples = (
        panel.loc[panel["year"].lt(split_year)].copy(),
        panel.loc[panel["year"].ge(split_year)].copy(),
    )
    for sample, period in zip(split_samples, period_labels, strict=True):
        fit = _fit_model(
            sample,
            outcome="nonperforming_rate_bps",
            model_number=5,
            solver="np.linalg.lstsq",
        )
        results.append(
            validity_rows(
                fit,
                check="Pre/post-2000 ARPA period split",
                period=period,
                outcome_units="basis points",
            )
        )

    split_sample = _model5_sample(panel)
    split_sample["post_period"] = split_sample["year"].ge(split_year).astype(float)
    weather_terms = _model_terms(SPECIFICATION_LAGS[5])
    interaction_terms = []
    for term in weather_terms:
        interaction = f"post_x_{term}"
        split_sample[interaction] = split_sample[term] * split_sample["post_period"]
        interaction_terms.append(interaction)
    formula = (
        "nonperforming_rate_bps ~ "
        f"{' + '.join([*weather_terms, 'post_period', *interaction_terms, *SPLINE_COLUMNS])} "
        "| CERT"
    )
    split_sample["CERT"] = split_sample["CERT"].astype("category")
    interaction_fit = pf.feols(
        formula,
        data=split_sample,
        vcov={"CRV1": "CERT + year"},
        fixef_rm="none",
        store_data=False,
    )
    interaction_results = interaction_fit.tidy().copy()
    interaction_results.index.name = "term"
    interaction_results = interaction_results.reset_index().rename(
        columns={
            "Estimate": "estimate",
            "Std. Error": "std_error",
            "Pr(>|t|)": "p_value",
        }
    )
    interaction_results = interaction_results.loc[
        interaction_results["term"].str.startswith("post_x_")
    ].copy()
    interaction_results["term"] = interaction_results["term"].str.removeprefix(
        "post_x_"
    )
    interaction_results["n"] = len(split_sample)
    results.append(
        validity_rows(
            interaction_results,
            check="Post-minus-pre interaction",
            period=(
                "Post-ARPA coefficient change"
                if pre_2001_exists
                else "Post-median coefficient change"
            ),
            outcome_units="basis points",
        )
    )

    validity = pd.concat(results, ignore_index=True)
    if (
        validity.isna().any().any()
        or not np.isfinite(validity[["estimate", "std_error", "p_value"]]).all().all()
    ):
        raise ValueError("Extension D validity estimates contain non-finite values.")

    weather = panel.loc[:, ["CERT", "year", *WEATHER_COLUMNS]].copy()
    placebo_panel = _attach_future_weather(panel, weather)
    placebo_panel = _add_precipitation_squares(placebo_panel, (0, 1, 2))
    for lead in (1, 2):
        placebo_panel[f"precipitation_mm_sq_lead{lead}"] = (
            placebo_panel[f"precipitation_mm_lead{lead}"] ** 2
        )
    lead_terms = [
        f"{term}_lead{lead}"
        for lead in (1, 2)
        for term in ("edd_30_60", "gdd_10_30", "precipitation_mm")
    ]
    lead_terms.extend(f"precipitation_mm_sq_lead{lead}" for lead in (1, 2))
    control_terms = _model_terms((0, 1, 2))
    placebo_predictors = [*control_terms, *lead_terms, *SPLINE_COLUMNS]
    placebo_panel = (
        placebo_panel.loc[placebo_panel["weather_complete"].fillna(False)]
        .dropna(
            subset=[
                "nonperforming_rate_bps",
                "CERT",
                "year",
                *placebo_predictors,
            ]
        )
        .copy()
    )
    placebo_panel["CERT"] = placebo_panel["CERT"].astype("category")
    placebo_fit = pf.feols(
        f"nonperforming_rate_bps ~ {' + '.join(placebo_predictors)} | CERT",
        data=placebo_panel,
        vcov={"CRV1": "CERT + year"},
        fixef_rm="none",
        store_data=False,
    )
    coefficient_names = list(placebo_fit.coef().index)
    tested_terms = [
        f"{weather}_lead{lead}"
        for lead in (1, 2)
        for weather in ("edd_30_60", "gdd_10_30")
    ]
    missing_terms = set(tested_terms) - set(coefficient_names)
    if missing_terms:
        raise ValueError(
            f"Placebo regression is missing lead coefficients: {sorted(missing_terms)}"
        )
    restriction = np.zeros((len(tested_terms), len(coefficient_names)))
    for row_index, term in enumerate(tested_terms):
        restriction[row_index, coefficient_names.index(term)] = 1
    placebo_test = placebo_fit.wald_test(
        R=restriction,
        q=np.zeros(len(tested_terms)),
        distribution="chi2",
    )
    placebo = pd.DataFrame(
        [
            {
                "test": "Joint future-weather leads",
                "null_hypothesis": "EDD and GDD leads at t+1 and t+2 are jointly zero",
                "statistic_type": "Wald chi-square",
                "statistic": placebo_test.stat,
                "degrees_of_freedom": placebo_test.df1,
                "p_value": placebo_test.pvalue,
                "n": len(placebo_panel),
                "tested_terms": "; ".join(tested_terms),
            }
        ]
    )
    if not np.isfinite(placebo[["statistic", "p_value"]]).all().all():
        raise ValueError("Extension D placebo test contains non-finite values.")

    return validity, placebo


def _extension_d_precision(
    panel: pd.DataFrame,
    weights: pd.DataFrame,
    results_dir: Path,
) -> pd.DataFrame:
    table2_path = results_dir / "table2_replication.csv"
    table5_path = results_dir / "table5_geographic_concentration.csv"
    missing = [path for path in (table2_path, table5_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing baseline precision inputs: " + ", ".join(map(str, missing))
        )
    table2 = pd.read_csv(table2_path)
    table5 = pd.read_csv(table5_path)
    heat_terms = {
        f"{weather}_lag{lag}"
        for weather in ("edd_30_60", "gdd_10_30")
        for lag in (1, 2)
    }
    baseline = table2.loc[
        table2["model"].eq(5) & table2["term"].isin(heat_terms)
    ].copy()
    single_county = table5.loc[
        table5["group"].eq("one_county") & table5["term"].isin(heat_terms)
    ].copy()
    baseline["source"] = "Baseline Model 5"
    single_county["source"] = "Table 5: single-county banks"
    source_results = pd.concat([baseline, single_county], ignore_index=True)
    expected_count = 2 * len(heat_terms)
    if len(source_results) != expected_count:
        raise ValueError(
            "Expected baseline Model 5 and single-county estimates for all "
            "lagged EDD/GDD terms."
        )

    baseline_sample = _model5_sample(panel)
    county_counts = (
        weights.groupby(["CERT", "year"])["fips"].nunique().groupby("CERT").mean()
    )
    one_county_banks = county_counts.index[county_counts.eq(1)]
    single_county_sample = _model5_sample(
        panel.loc[panel["CERT"].isin(one_county_banks)].copy()
    )
    precision_rows = []
    for row in source_results.itertuples(index=False):
        sample = (
            baseline_sample
            if row.source == "Baseline Model 5"
            else single_county_sample
        )
        weather_sd = float(sample[row.term].std(ddof=1))
        estimate = float(row.estimate)
        std_error = float(row.std_error)
        if (
            not np.isfinite([weather_sd, estimate, std_error]).all()
            or weather_sd <= 0
            or std_error < 0
        ):
            raise ValueError(f"Invalid precision inputs for {row.source}, {row.term}.")
        upper_95 = estimate + 1.96 * std_error
        mde_80 = 2.8 * std_error
        precision_rows.append(
            {
                "source": row.source,
                "term": row.term,
                "weather_measure": "EDD" if row.term.startswith("edd_") else "GDD",
                "lag": int(row.term[-1]),
                "estimate_bp_per_degree_day": estimate,
                "std_error_bp_per_degree_day": std_error,
                "upper_95_ci_bp_per_degree_day": upper_95,
                "mde_80_power_bp_per_degree_day": mde_80,
                "weather_sd_degree_days": weather_sd,
                "estimate_bp_per_1sd": estimate * weather_sd,
                "upper_95_ci_bp_per_1sd": upper_95 * weather_sd,
                "mde_80_power_bp_per_1sd": mde_80 * weather_sd,
                "n": int(row.n),
            }
        )
    precision = pd.DataFrame(precision_rows)
    numeric = precision.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Extension D precision bounds contain non-finite values.")
    return precision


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


def _export_csv_results(source_dir: Path, destination_dir: Path) -> list[Path]:
    source_files = sorted(
        path
        for path in source_dir.glob("*.csv")
        if path.is_file() and not path.name.startswith(".")
    )
    if not source_files:
        raise FileNotFoundError(f"No result CSV files found in {source_dir}.")
    destination_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for source in source_files:
        destination = destination_dir / source.name
        shutil.copy2(source, destination)
        exported.append(destination)
    return exported


def _print_extension_summary(
    extension_a: pd.DataFrame,
    extension_b: pd.DataFrame,
    extension_c: pd.DataFrame,
) -> None:
    weather_terms = [
        "edd_30_60_lag1",
        "gdd_10_30_lag1",
        "edd_30_60_lag2",
        "gdd_10_30_lag2",
    ]
    for label, results in (
        ("Extension A: time controls", extension_a),
        ("Extension B: exposure weighting", extension_b),
        ("Extension C: delinquency margins", extension_c),
    ):
        display = results.loc[
            results["term"].isin(weather_terms),
            [
                column
                for column in (
                    "model",
                    "time_controls",
                    "weighting",
                    "outcome_label",
                    "term",
                    "estimate",
                    "std_error",
                    "n",
                )
                if column in results.columns
            ],
        ]
        print(f"\n{label}")
        print(
            display.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )


def main() -> None:
    global ANALYSIS_PATH, COUNTY_WEATHER_PATH, PROCESSED_DIR
    global PROCESSED_RESULTS_DIR, TRACKED_RESULTS_DIR, WEIGHTS_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--processed-results-dir", type=Path, default=PROCESSED_RESULTS_DIR
    )
    parser.add_argument("--results-dir", type=Path, default=TRACKED_RESULTS_DIR)
    args = parser.parse_args()
    PROCESSED_DIR = args.processed_dir
    ANALYSIS_PATH = PROCESSED_DIR / "analysis_panel_1990_2019.parquet"
    WEIGHTS_PATH = PROCESSED_DIR / "bank_county_weights_1990_2019.parquet"
    COUNTY_WEATHER_PATH = (
        PROCESSED_DIR / "prism_weather" / "county_weather_seasonal_1990_2019.parquet"
    )
    PROCESSED_RESULTS_DIR = args.processed_results_dir
    TRACKED_RESULTS_DIR = args.results_dir

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    panel, weights, county_weather = _load_inputs()
    PROCESSED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    extension_a = _extension_a(panel)
    extension_b = _extension_b(panel, weights, county_weather)
    extension_c = _extension_c(panel)
    extension_d_validity, extension_d_placebo = _extension_d_validity(panel)
    extension_d_precision = _extension_d_precision(
        panel, weights, PROCESSED_RESULTS_DIR
    )

    extension_paths = {
        "extension_a_time_controls.csv": extension_a,
        "extension_b_exposure_weights.csv": extension_b,
        "extension_c_delinquency_margins.csv": extension_c,
        "extension_d_validity_and_mechanisms.csv": extension_d_validity,
        "extension_d_placebo_lead_test.csv": extension_d_placebo,
        "extension_d_precision_bounds.csv": extension_d_precision,
    }
    for filename, result in extension_paths.items():
        _atomic_csv(result, PROCESSED_RESULTS_DIR / filename)

    exported = _export_csv_results(PROCESSED_RESULTS_DIR, TRACKED_RESULTS_DIR)
    _print_extension_summary(extension_a, extension_b, extension_c)
    logging.info(
        "Wrote six extension tables to %s and exported %s CSV result files to %s",
        PROCESSED_RESULTS_DIR,
        len(exported),
        TRACKED_RESULTS_DIR,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the Stage 4 baseline panel and replicate Tables 1 and 2."""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from patsy import dmatrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RIS_PATH = PROJECT_ROOT / "data" / "processed" / "fdic_ris_1990_2019.parquet"
WEATHER_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "prism_weather"
    / "bank_weather_exposure_1990_2019.parquet"
)
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "analysis_panel_1990_2019.parquet"
RESULTS_DIR = PROJECT_ROOT / "data" / "processed" / "results"
TABLE1_PATH = RESULTS_DIR / "table1_summary.csv"
TABLE2_PATH = RESULTS_DIR / "table2_replication.csv"

START_YEAR = 1990
END_YEAR = 2019
SPLINE_DF = 4
FOREIGN_SHARE_COLUMN = "table1_foreign_share_lt_0_1"
WEATHER_COLUMNS = ("gdd_10_30", "edd_30_60", "precipitation_mm", "tmax_mean_c")
RATE_SPECS = {
    "past_due_30_89": ("past_due_30_89_volume", 2001),
    "past_due_90_plus": ("past_due_90_plus_volume", START_YEAR),
    "nonaccrual": ("nonaccrual_volume", START_YEAR),
    "nonperforming": ("nonperforming_volume", START_YEAR),
    "delinquent": ("delinquent_volume", 2001),
}
SPECIFICATION_LAGS = {
    1: (0,),
    2: (1,),
    3: (2,),
    4: (0, 1),
    5: (1, 2),
    6: (0, 1, 2),
}
PUBLISHED_N = {
    1: 167_141,
    2: 164_632,
    3: 162_154,
    4: 164_632,
    5: 162_154,
    6: 162_154,
}
PUBLISHED_OUTCOME_SD_BPS = {
    1: 251,
    2: 252,
    3: 252,
    4: 252,
    5: 252,
    6: 252,
}
PUBLISHED_WEATHER_COEFFICIENTS = {
    (1, "edd_30_60"): (0.003, 0.069, ""),
    (1, "gdd_10_30"): (-0.002, 0.011, ""),
    (2, "edd_30_60_lag1"): (-0.019, 0.067, ""),
    (2, "gdd_10_30_lag1"): (0.018, 0.013, ""),
    (3, "edd_30_60_lag2"): (0.012, 0.053, ""),
    (3, "gdd_10_30_lag2"): (0.018, 0.012, ""),
    (4, "edd_30_60"): (-0.001, 0.068, ""),
    (4, "gdd_10_30"): (-0.002, 0.010, ""),
    (4, "edd_30_60_lag1"): (-0.019, 0.066, ""),
    (4, "gdd_10_30_lag1"): (0.017, 0.013, ""),
    (5, "edd_30_60_lag1"): (-0.014, 0.065, ""),
    (5, "gdd_10_30_lag1"): (0.017, 0.013, ""),
    (5, "edd_30_60_lag2"): (0.001, 0.052, ""),
    (5, "gdd_10_30_lag2"): (0.018, 0.010, "*"),
    (6, "edd_30_60"): (-0.009, 0.067, ""),
    (6, "gdd_10_30"): (0.003, 0.011, ""),
    (6, "edd_30_60_lag1"): (-0.018, 0.066, ""),
    (6, "gdd_10_30_lag1"): (0.017, 0.013, ""),
    (6, "edd_30_60_lag2"): (0.003, 0.050, ""),
    (6, "gdd_10_30_lag2"): (0.019, 0.011, "*"),
}
PUBLISHED_TABLE1 = {
    "outstanding_volume": (25_110.87, 170_714.98, 1990),
    "past_due_30_89_volume": (199.93, 2_999.57, 2001),
    "past_due_90_plus_volume": (63.36, 771.70, START_YEAR),
    "nonaccrual_volume": (245.79, 4_961.18, START_YEAR),
    "nonperforming_volume": (309.15, 5_481.74, START_YEAR),
    "delinquent_volume": (524.19, 9_715.33, 2001),
    "past_due_30_89_rate_pp": (0.28, 0.67, 2001),
    "past_due_90_plus_rate_pp": (0.21, 0.85, START_YEAR),
    "nonaccrual_rate_pp": (0.52, 2.05, START_YEAR),
    "nonperforming_rate_pp": (0.75, 2.51, START_YEAR),
    "delinquent_rate_pp": (0.66, 1.63, 2001),
    "tmax_mean_c": (18.56, 4.71, START_YEAR),
    "precipitation_mm": (975.19, 354.55, START_YEAR),
    "gdd_10_30": (2_457.77, 850.15, START_YEAR),
    "edd_30_60": (70.97, 75.71, START_YEAR),
}
TABLE1_LABELS = {
    "outstanding_volume": "Total outstanding volume ($1k)",
    "past_due_30_89_volume": "30-89 days past-due volume ($1k)",
    "past_due_90_plus_volume": "90+ days past-due volume ($1k)",
    "nonaccrual_volume": "Non-accrual volume ($1k)",
    "nonperforming_volume": "Non-performing volume ($1k)",
    "delinquent_volume": "Delinquent volume ($1k)",
    "past_due_30_89_rate_pp": "30-89 days past-due rate (pp)",
    "past_due_90_plus_rate_pp": "90+ days past-due rate (pp)",
    "nonaccrual_rate_pp": "Non-accrual rate (pp)",
    "nonperforming_rate_pp": "Non-performing rate (pp)",
    "delinquent_rate_pp": "Delinquent rate (pp)",
    "tmax_mean_c": "T-max (C)",
    "precipitation_mm": "Precipitation (mm)",
    "gdd_10_30": "GDD (10-30 C)",
    "edd_30_60": "EDD (30-60 C)",
}


def _normalize_cert(values: pd.Series) -> pd.Series:
    cert = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    if cert.isna().any() or cert.eq("").any():
        raise ValueError("Bank CERT contains missing or empty values.")
    return cert


def _require_unique_keys(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    if frame[keys].isna().any().any():
        raise ValueError(f"{label} contains missing values in key columns {keys}.")
    if frame.duplicated(keys).any():
        raise ValueError(f"{label} contains duplicate rows for keys {keys}.")


def _add_weather_lags(
    panel: pd.DataFrame, weather: pd.DataFrame, max_lag: int = 2
) -> pd.DataFrame:
    lag_weather = weather.loc[:, ["CERT", "year", *WEATHER_COLUMNS]].copy()
    _require_unique_keys(lag_weather, ["CERT", "year"], "Bank weather")

    result = panel.copy()
    for lag in range(1, max_lag + 1):
        source = lag_weather.rename(
            columns={
                "year": "target_year",
                **{column: f"{column}_lag{lag}" for column in WEATHER_COLUMNS},
            }
        )
        source["target_year"] = source["target_year"] + lag
        source = source.rename(columns={"target_year": "year"})
        result = result.merge(
            source,
            on=["CERT", "year"],
            how="left",
            validate="one_to_one",
        )
    return result


def _add_year_spline(frame: pd.DataFrame) -> pd.DataFrame:
    years = pd.DataFrame({"year": np.arange(START_YEAR, END_YEAR + 1)})
    basis = dmatrix(
        f"cr(year, df={SPLINE_DF}, "
        f"lower_bound={START_YEAR}, upper_bound={END_YEAR}) - 1",
        years,
        return_type="dataframe",
    )
    basis.columns = [f"year_spline_{index}" for index in range(1, SPLINE_DF + 1)]
    year_basis = pd.concat([years, basis.reset_index(drop=True)], axis=1)
    return frame.merge(year_basis, on="year", how="left", validate="many_to_one")


def _winsorize(
    values: pd.Series,
    reference_sample: pd.Series,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
) -> pd.Series:
    reference_values = values.loc[reference_sample & values.notna()]
    if reference_values.empty:
        raise ValueError("Cannot winsorize with an empty reference sample.")
    lower, upper = reference_values.quantile([lower_quantile, upper_quantile])
    return values.clip(lower=lower, upper=upper)


def _build_analysis_panel() -> pd.DataFrame:
    ris = pd.read_parquet(RIS_PATH)
    required_ris = {
        "CERT",
        "year",
        "production_ag_volume",
        "past_due_30_89_volume",
        "past_due_90_plus_volume",
        "nonaccrual_volume",
        FOREIGN_SHARE_COLUMN,
    }
    missing_ris = required_ris - set(ris.columns)
    if missing_ris:
        raise ValueError(f"RIS panel is missing columns: {sorted(missing_ris)}")

    ris = ris.loc[ris[FOREIGN_SHARE_COLUMN].fillna(False).astype(bool)].copy()
    ris["CERT"] = _normalize_cert(ris["CERT"])
    ris["year"] = pd.to_numeric(ris["year"], errors="raise").astype("int16")
    ris = ris.loc[ris["year"].between(START_YEAR, END_YEAR)].copy()
    _require_unique_keys(ris, ["CERT", "year"], "Filtered RIS panel")

    weather = pd.read_parquet(WEATHER_PATH)
    required_weather = {"CERT", "year", "season", *WEATHER_COLUMNS}
    missing_weather = required_weather - set(weather.columns)
    if missing_weather:
        raise ValueError(f"Weather panel is missing columns: {sorted(missing_weather)}")
    weather = weather.loc[weather["season"].eq("jan_dec")].copy()
    weather["CERT"] = _normalize_cert(weather["CERT"])
    weather["year"] = pd.to_numeric(weather["year"], errors="raise").astype("int16")
    _require_unique_keys(weather, ["CERT", "year"], "Jan-Dec weather panel")

    panel = ris.merge(
        weather[["CERT", "year", *WEATHER_COLUMNS]],
        on=["CERT", "year"],
        how="left",
        validate="one_to_one",
    )
    panel["weather_complete"] = panel[list(WEATHER_COLUMNS)].notna().all(axis=1)
    panel["outstanding_volume"] = pd.to_numeric(
        panel["production_ag_volume"], errors="coerce"
    )

    panel["nonperforming_volume"] = pd.to_numeric(
        panel["past_due_90_plus_volume"], errors="coerce"
    ) + pd.to_numeric(panel["nonaccrual_volume"], errors="coerce")
    panel["delinquent_volume"] = (
        pd.to_numeric(panel["past_due_30_89_volume"], errors="coerce")
        + panel["nonperforming_volume"]
    )

    for rate_name, (volume_name, first_year) in RATE_SPECS.items():
        rate_column = f"{rate_name}_rate_pp"
        raw_column = f"{rate_column}_raw"
        numerator = pd.to_numeric(panel[volume_name], errors="coerce")
        denominator = panel["outstanding_volume"].where(
            panel["outstanding_volume"].gt(0)
        )
        panel[raw_column] = numerator.div(denominator).mul(100)
        panel.loc[panel["year"].lt(first_year), raw_column] = np.nan

        reference_sample = panel["weather_complete"] & panel["year"].ge(first_year)
        panel[rate_column] = _winsorize(panel[raw_column], reference_sample)
        panel[f"{rate_name}_rate_bps"] = panel[rate_column] * 100

    panel = _add_weather_lags(panel, weather)
    panel = _add_year_spline(panel)
    panel = panel.sort_values(["CERT", "year"], kind="stable").reset_index(drop=True)
    return panel


def _table1_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column, (paper_mean, paper_sd, first_year) in PUBLISHED_TABLE1.items():
        sample = panel.loc[
            panel["weather_complete"] & panel["year"].ge(first_year), column
        ].dropna()
        rows.append(
            {
                "variable": column,
                "label": TABLE1_LABELS[column],
                "first_year": first_year,
                "last_year": END_YEAR,
                "replication_n": len(sample),
                "replication_mean": sample.mean(),
                "replication_sd": sample.std(ddof=1),
                "published_n": np.nan,
                "published_mean": paper_mean,
                "published_sd": paper_sd,
            }
        )
    return pd.DataFrame(rows)


def _regression_predictors(lags: tuple[int, ...]) -> list[str]:
    predictors = []
    for lag in lags:
        suffix = "" if lag == 0 else f"_lag{lag}"
        predictors.extend(
            [
                f"edd_30_60{suffix}",
                f"gdd_10_30{suffix}",
                f"precipitation_mm{suffix}",
                f"precipitation_mm_sq{suffix}",
            ]
        )
    predictors.extend(f"year_spline_{index}" for index in range(1, SPLINE_DF))
    return predictors


def _estimate_specification(
    panel: pd.DataFrame, model_number: int
) -> tuple[pd.DataFrame, int]:
    if model_number not in SPECIFICATION_LAGS:
        raise ValueError(f"Unknown Table 2 specification: {model_number}")
    model_data = panel.loc[panel["weather_complete"].eq(True)].copy()
    for lag in SPECIFICATION_LAGS[model_number]:
        suffix = "" if lag == 0 else f"_lag{lag}"
        precipitation = f"precipitation_mm{suffix}"
        model_data[f"precipitation_mm_sq{suffix}"] = model_data[precipitation] ** 2

    predictors = _regression_predictors(SPECIFICATION_LAGS[model_number])
    required = [
        "nonperforming_rate_bps",
        "CERT",
        "year",
        "weather_complete",
        *predictors,
    ]
    model_data = model_data.dropna(subset=required).copy()
    if model_data.empty:
        raise ValueError(f"Specification {model_number} has no complete observations.")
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
    tidy["model"] = model_number
    tidy["n"] = len(model_data)
    return tidy, len(model_data)


def _significance_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def _table2_results(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = []
    model_rows = []
    for model_number in SPECIFICATION_LAGS:
        tidy, observations = _estimate_specification(panel, model_number)
        tidy["stars"] = tidy["p_value"].map(_significance_stars)
        tidy["published_estimate"] = np.nan
        tidy["published_std_error"] = np.nan
        tidy["published_stars"] = ""
        for index, row in tidy.iterrows():
            published = PUBLISHED_WEATHER_COEFFICIENTS.get((model_number, row["term"]))
            if published is not None:
                (
                    tidy.at[index, "published_estimate"],
                    tidy.at[index, "published_std_error"],
                    tidy.at[index, "published_stars"],
                ) = published
        tidy["published_n"] = PUBLISHED_N[model_number]
        tidy["published_outcome_sd_bps"] = PUBLISHED_OUTCOME_SD_BPS[model_number]
        tables.append(tidy)
        model_rows.append(
            {
                "model": model_number,
                "weather_lags": ",".join(map(str, SPECIFICATION_LAGS[model_number])),
                "n": observations,
                "published_n": PUBLISHED_N[model_number],
                "published_outcome_sd_bps": PUBLISHED_OUTCOME_SD_BPS[model_number],
            }
        )
    return pd.concat(tables, ignore_index=True), pd.DataFrame(model_rows)


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.stem}_",
            suffix=".parquet",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        frame.to_parquet(temporary_path, index=False, compression="snappy")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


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


def _print_comparisons(
    table1: pd.DataFrame, table2: pd.DataFrame, model_summary: pd.DataFrame
) -> None:
    display = table1.copy()
    display["paper mean (SD)"] = display.apply(
        lambda row: f"{row['published_mean']:.2f} ({row['published_sd']:.2f})",
        axis=1,
    )
    display["replication mean (SD)"] = display.apply(
        lambda row: f"{row['replication_mean']:.2f} ({row['replication_sd']:.2f})",
        axis=1,
    )
    print("\nTable 1: paper vs. replication")
    print(
        display[
            ["label", "replication_n", "paper mean (SD)", "replication mean (SD)"]
        ].to_string(index=False)
    )

    weather_results = table2.loc[
        table2["term"].isin([term for _, term in PUBLISHED_WEATHER_COEFFICIENTS])
    ].copy()
    weather_results["paper coefficient (SE)"] = weather_results.apply(
        lambda row: (
            ""
            if pd.isna(row["published_estimate"])
            else f"{row['published_estimate']:.3f}"
            f"{row['published_stars']} ({row['published_std_error']:.3f})"
        ),
        axis=1,
    )
    weather_results["replication coefficient (SE)"] = weather_results.apply(
        lambda row: f"{row['estimate']:.3f}{row['stars']} ({row['std_error']:.3f})",
        axis=1,
    )
    print("\nTable 2: published weather coefficients vs. replication")
    print(
        weather_results[
            [
                "model",
                "term",
                "paper coefficient (SE)",
                "replication coefficient (SE)",
                "n",
                "published_n",
            ]
        ].to_string(index=False)
    )
    print("\nTable 2 model sample sizes")
    print(model_summary.to_string(index=False))


def main() -> None:
    global OUTPUT_PATH, RESULTS_DIR, RIS_PATH, TABLE1_PATH, TABLE2_PATH, WEATHER_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed"
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    RIS_PATH = args.processed_dir / "fdic_ris_1990_2019.parquet"
    WEATHER_PATH = (
        args.processed_dir / "prism_weather" / "bank_weather_exposure_1990_2019.parquet"
    )
    OUTPUT_PATH = args.processed_dir / "analysis_panel_1990_2019.parquet"
    RESULTS_DIR = args.results_dir
    TABLE1_PATH = RESULTS_DIR / "table1_summary.csv"
    TABLE2_PATH = RESULTS_DIR / "table2_replication.csv"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.info(
        "Using a four-basis natural cubic spline over 1990-2019. "
        "The paper does not report knot locations; Patsy places its default "
        "interior knots from the complete, evenly spaced year grid. One basis "
        "direction is absorbed by bank fixed effects, so three independent "
        "spline columns enter each regression."
    )
    panel = _build_analysis_panel()
    table1 = _table1_summary(panel)
    table2, model_summary = _table2_results(panel)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_parquet(panel, OUTPUT_PATH)
    _atomic_csv(table1, TABLE1_PATH)
    _atomic_csv(table2, TABLE2_PATH)
    _print_comparisons(table1, table2, model_summary)
    logging.info("Saved analysis panel to %s", OUTPUT_PATH)
    logging.info("Saved Table 1 summary to %s", TABLE1_PATH)
    logging.info("Saved Table 2 results to %s", TABLE2_PATH)


if __name__ == "__main__":
    main()

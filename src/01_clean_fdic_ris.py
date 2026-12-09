#!/usr/bin/env python3
"""Stream and clean quarterly FDIC RIS Call Report data for 1990-2019."""

from __future__ import annotations

import argparse
import csv
import gzip
import logging
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "fdic_ris_1990_2019.parquet"
START_YEAR = 1990
END_YEAR = 2019
CHUNK_SIZE = 50_000

RAW_COLUMNS = {
    "CERT",
    "REPDTE",
    "ASSET",
    "DEP",
    "LNLSNET",
    "LNAG",
    "LNAGDOM",
    "LNAGFOR",
    "LNREAG",
    "P3AG",
    "P3AGSM",
    "P9AG",
    "P9AGSM",
    "NAAG",
    "NAAGSM",
}

NUMERIC_COLUMNS = sorted(RAW_COLUMNS - {"CERT", "REPDTE"})
STATUS_FIELD_PAIRS = {
    "past_due_30_89": ("P3AG", "P3AGSM"),
    "past_due_90_plus": ("P9AG", "P9AGSM"),
    "nonaccrual": ("NAAG", "NAAGSM"),
}

QUARTER_TABLE_COLUMNS = [
    "cert",
    "report_date",
    "year",
    "quarter",
    "assets",
    "deposits",
    "net_loans",
    "production_ag",
    "domestic_ag",
    "foreign_ag",
    "farmland_ag",
    "past_due_30_89",
    "past_due_90_plus",
    "nonaccrual",
]

ANNUAL_QUERY = """
SELECT
    cert,
    year,
    COUNT(*) AS quarter_rows,
    COUNT(DISTINCT quarter) AS quarter_count,
    SUM(CASE WHEN assets IS NOT NULL THEN 1 ELSE 0 END) AS assets_count,
    SUM(CASE WHEN deposits IS NOT NULL THEN 1 ELSE 0 END) AS deposits_count,
    SUM(CASE WHEN net_loans IS NOT NULL THEN 1 ELSE 0 END) AS net_loans_count,
    SUM(CASE WHEN production_ag IS NOT NULL THEN 1 ELSE 0 END) AS production_ag_count,
    SUM(CASE WHEN farmland_ag IS NOT NULL THEN 1 ELSE 0 END) AS farmland_ag_count,
    SUM(CASE WHEN domestic_ag IS NOT NULL THEN 1 ELSE 0 END) AS domestic_ag_count,
    SUM(CASE WHEN foreign_ag IS NOT NULL THEN 1 ELSE 0 END) AS foreign_ag_count,
    SUM(CASE WHEN past_due_30_89 IS NOT NULL THEN 1 ELSE 0 END) AS past_due_30_89_count,
    SUM(CASE WHEN past_due_90_plus IS NOT NULL THEN 1 ELSE 0 END) AS past_due_90_plus_count,
    SUM(CASE WHEN nonaccrual IS NOT NULL THEN 1 ELSE 0 END) AS nonaccrual_count,
    AVG(assets) AS assets,
    AVG(deposits) AS deposits,
    AVG(net_loans) AS net_loans_volume,
    AVG(production_ag) AS production_ag_volume,
    AVG(farmland_ag) AS farmland_ag_volume,
    AVG(domestic_ag) AS domestic_ag_volume,
    AVG(foreign_ag) AS foreign_ag_volume,
    AVG(past_due_30_89) AS past_due_30_89_volume,
    AVG(past_due_90_plus) AS past_due_90_plus_volume,
    AVG(nonaccrual) AS nonaccrual_volume,
    SUM(COALESCE(domestic_ag, 0)) AS domestic_ag_sum,
    SUM(COALESCE(foreign_ag, 0)) AS foreign_ag_sum
FROM quarterly
GROUP BY cert, year
"""

SUMMARY_VARIABLES = [
    ("outstanding_volume", "Total Outstanding Volume ($1k)"),
    ("past_due_30_89_volume", "30-89 Days Past-due Volume ($1k)"),
    ("past_due_90_plus_volume", "90+ Days Past-due Volume ($1k)"),
    ("nonaccrual_volume", "Non-accrual Volume ($1k)"),
    ("nonperforming_volume", "Non-performing Volume ($1k)"),
    ("delinquent_volume", "Delinquent Volume ($1k)"),
    ("past_due_30_89_rate_pp", "30-89 Days Past-due Rate (pp)"),
    ("past_due_90_plus_rate_pp", "90+ Days Past-due Rate (pp)"),
    ("nonaccrual_rate_pp", "Non-accrual Rate (pp)"),
    ("nonperforming_rate_pp", "Non-performing Rate (pp)"),
    ("delinquent_rate_pp", "Delinquent Rate (pp)"),
]


def _period_year(path: Path) -> int | None:
    stem = path.name.removesuffix(".gz").removesuffix(".CSV")
    period = stem[-4:]
    if len(period) != 4 or not period.isdigit():
        return None
    year_suffix = int(period[:2])
    return 1900 + year_suffix if year_suffix >= 90 else 2000 + year_suffix


def _quarter_files() -> list[Path]:
    files = [
        path
        for path in RAW_DIR.glob("ris*-csv/ris????/FTS*.CSV*")
        if (year := _period_year(path)) is not None and START_YEAR <= year <= END_YEAR
    ]
    return sorted(files)


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _coalesce_status_fields(
    frame: pd.DataFrame, primary: str, alternative: str, label: str
) -> pd.Series:
    left = _numeric(frame[primary])
    right = _numeric(frame[alternative])
    both_reported = left.notna() & right.notna()
    disagreements = both_reported & ~np.isclose(left.fillna(0), right.fillna(0))
    if disagreements.any():
        raise ValueError(
            f"Conflicting values in {primary} and {alternative} for {label}; "
            "cannot safely coalesce these status fields."
        )
    return left.combine_first(right)


def _check_file_columns(path: Path) -> None:
    open_file = gzip.open if path.suffix.lower() == ".gz" else Path.open
    with open_file(path, "rt", newline="", encoding="latin-1") as source:
        header = set(next(csv.reader(source)))
    missing = RAW_COLUMNS - header
    if missing:
        raise ValueError(
            f"{path} is missing required RIS columns: {', '.join(sorted(missing))}"
        )


def _read_quarters(connection: sqlite3.Connection) -> tuple[int, int]:
    files = _quarter_files()
    if not files:
        raise FileNotFoundError(
            f"No FTS CSV files for {START_YEAR}-{END_YEAR} found under {RAW_DIR}"
        )

    connection.execute(
        """
        CREATE TABLE quarterly (
            cert TEXT NOT NULL,
            report_date TEXT NOT NULL,
            year INTEGER NOT NULL,
            quarter INTEGER NOT NULL,
            assets REAL,
            deposits REAL,
            net_loans REAL,
            production_ag REAL,
            domestic_ag REAL,
            foreign_ag REAL,
            farmland_ag REAL,
            past_due_30_89 REAL,
            past_due_90_plus REAL,
            nonaccrual REAL,
            UNIQUE (cert, report_date)
        )
        """
    )

    rows_read = 0
    rows_in_period = 0
    usecols = sorted(RAW_COLUMNS)
    for path in files:
        _check_file_columns(path)
        file_rows = 0
        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            dtype={"CERT": "string", "REPDTE": "string"},
            chunksize=CHUNK_SIZE,
            encoding="latin-1",
            thousands=",",
            keep_default_na=True,
        ):
            rows_read += len(chunk)
            file_rows += len(chunk)
            chunk["CERT"] = chunk["CERT"].str.strip()
            dates = pd.to_datetime(chunk["REPDTE"], errors="coerce")
            invalid = chunk["CERT"].isna() | chunk["CERT"].eq("") | dates.isna()
            if invalid.any():
                raise ValueError(
                    f"{path} contains {int(invalid.sum())} rows with a missing "
                    "CERT or an invalid REPDTE."
                )

            in_period = dates.dt.year.between(START_YEAR, END_YEAR)
            if not in_period.any():
                continue
            chunk = chunk.loc[in_period].copy()
            dates = dates.loc[in_period]
            rows_in_period += len(chunk)

            for column in NUMERIC_COLUMNS:
                chunk[column] = _numeric(chunk[column])

            status_values = {
                name: _coalesce_status_fields(chunk, primary, alternative, str(path))
                for name, (primary, alternative) in STATUS_FIELD_PAIRS.items()
            }

            domestic = chunk["LNAGDOM"]
            foreign = chunk["LNAGFOR"].copy()
            foreign = foreign.mask(domestic.notna() & foreign.isna(), 0)

            quarter_rows = pd.DataFrame(
                {
                    "cert": chunk["CERT"].astype(str),
                    "report_date": dates.dt.strftime("%Y-%m-%d"),
                    "year": dates.dt.year.astype("int16"),
                    "quarter": dates.dt.quarter.astype("int8"),
                    "assets": chunk["ASSET"],
                    "deposits": chunk["DEP"],
                    "net_loans": chunk["LNLSNET"],
                    "production_ag": chunk["LNAG"],
                    "domestic_ag": domestic,
                    "foreign_ag": foreign,
                    "farmland_ag": chunk["LNREAG"],
                    "past_due_30_89": status_values["past_due_30_89"],
                    "past_due_90_plus": status_values["past_due_90_plus"],
                    "nonaccrual": status_values["nonaccrual"],
                },
                columns=QUARTER_TABLE_COLUMNS,
            )
            quarter_rows.to_sql(
                "quarterly",
                connection,
                if_exists="append",
                index=False,
                chunksize=5_000,
            )

        logging.info(
            "Read %s rows from %s",
            f"{file_rows:,}",
            path.relative_to(RAW_DIR),
        )

    connection.execute("CREATE INDEX quarterly_bank_year ON quarterly (cert, year)")
    logging.info("Quarterly records read: %s", f"{rows_read:,}")
    logging.info(
        "Quarterly records dated %s-%s: %s",
        START_YEAR,
        END_YEAR,
        f"{rows_in_period:,}",
    )
    return rows_read, rows_in_period


def _log_count(stage: str, frame: pd.DataFrame) -> None:
    logging.info(
        "%s: %s bank-year rows (%s banks)",
        stage,
        f"{len(frame):,}",
        f"{frame['cert'].nunique():,}",
    )


def _winsorize(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return series
    lower, upper = valid.quantile([0.005, 0.995])
    return series.clip(lower=lower, upper=upper)


def _print_table1_summary(frame: pd.DataFrame) -> None:
    stats_rows = []
    for column, label in SUMMARY_VARIABLES:
        values = frame[column].dropna()
        if values.empty:
            continue
        stats_rows.append(
            {
                "Variable": label,
                "Min.": values.min(),
                "Max.": values.max(),
                "Mean": values.mean(),
                "SD": values.std(),
                "P25": values.quantile(0.25),
                "Median": values.median(),
                "P75": values.quantile(0.75),
            }
        )
    stats = pd.DataFrame(stats_rows).set_index("Variable")
    print("\nTable 1-style statistics (foreign agricultural loan share < 0.10)")
    print(stats.to_string(float_format=lambda value: f"{value:,.2f}"))
    print(
        "Note: The paper's Table 1 also excludes bank-years with missing weather; "
        "weather data are not part of this Stage 1 output."
    )


def main() -> None:
    global END_YEAR, OUTPUT_PATH, RAW_DIR, START_YEAR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must be no later than --end-year.")
    RAW_DIR = args.raw_dir
    OUTPUT_PATH = args.output_path
    START_YEAR = args.start_year
    END_YEAR = args.end_year

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fdic_ris_") as temporary_directory:
        database_path = Path(temporary_directory) / "quarterly.sqlite"
        with sqlite3.connect(database_path) as connection:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("PRAGMA temp_store = FILE")
            connection.execute("PRAGMA cache_size = -32768")
            _read_quarters(connection)
            annual = pd.read_sql_query(ANNUAL_QUERY, connection)

    _log_count("Annualized observations before sample filters", annual)

    complete_quarters = annual.loc[
        annual["quarter_rows"].eq(4) & annual["quarter_count"].eq(4)
    ].copy()
    _log_count("After requiring all four quarters", complete_quarters)

    reported_production = complete_quarters.loc[
        complete_quarters["production_ag_count"].eq(4)
    ].copy()
    _log_count(
        "After requiring reported production-ag loan volume", reported_production
    )

    qualifying_banks = set(
        reported_production.loc[
            reported_production["production_ag_volume"].gt(0), "cert"
        ]
    )
    bank_eligible = reported_production.loc[
        reported_production["cert"].isin(qualifying_banks)
    ].copy()
    _log_count(
        "After requiring non-zero ag exposure at least once per bank", bank_eligible
    )

    positive_bank_years = bank_eligible.loc[
        bank_eligible["production_ag_volume"].gt(0)
    ].copy()
    _log_count(
        "After requiring non-zero production-ag exposure by bank-year",
        positive_bank_years,
    )

    complete_status = positive_bank_years.loc[
        positive_bank_years["past_due_90_plus_count"].eq(4)
        & positive_bank_years["nonaccrual_count"].eq(4)
        & (
            positive_bank_years["year"].lt(2001)
            | positive_bank_years["past_due_30_89_count"].eq(4)
        )
    ].copy()
    _log_count("After requiring reported past-due/non-accrual volumes", complete_status)

    complete_foreign_share = complete_status.loc[
        complete_status["domestic_ag_count"].eq(4)
        & complete_status["foreign_ag_count"].eq(4)
    ].copy()
    foreign_denominator = (
        complete_foreign_share["domestic_ag_sum"]
        + complete_foreign_share["foreign_ag_sum"]
    )
    complete_foreign_share["foreign_ag_share"] = (
        complete_foreign_share["foreign_ag_sum"] / foreign_denominator
    )
    complete_foreign_share = complete_foreign_share.loc[
        foreign_denominator.gt(0) & complete_foreign_share["foreign_ag_share"].notna()
    ].copy()
    _log_count("After requiring a reported foreign-loan share", complete_foreign_share)

    sample = complete_foreign_share.loc[
        complete_foreign_share["foreign_ag_share"].lt(0.20)
    ].copy()
    _log_count("After applying the paper's <0.20 foreign-share restriction", sample)

    sample["outstanding_volume"] = sample["production_ag_volume"]
    sample["nonperforming_volume"] = (
        sample["past_due_90_plus_volume"] + sample["nonaccrual_volume"]
    )
    sample["delinquent_volume"] = (
        sample["past_due_30_89_volume"] + sample["nonperforming_volume"]
    )

    rate_volume_pairs = {
        "past_due_30_89_rate_pp": "past_due_30_89_volume",
        "past_due_90_plus_rate_pp": "past_due_90_plus_volume",
        "nonaccrual_rate_pp": "nonaccrual_volume",
        "nonperforming_rate_pp": "nonperforming_volume",
        "delinquent_rate_pp": "delinquent_volume",
    }
    for rate_column, volume_column in rate_volume_pairs.items():
        sample[rate_column] = sample[volume_column] / sample["outstanding_volume"] * 100
        sample[rate_column] = _winsorize(sample[rate_column])

    sample.loc[sample["farmland_ag_count"].ne(4), "farmland_ag_volume"] = np.nan
    sample.loc[sample["assets_count"].ne(4), "assets"] = np.nan
    sample.loc[sample["deposits_count"].ne(4), "deposits"] = np.nan
    sample.loc[sample["net_loans_count"].ne(4), "net_loans_volume"] = np.nan
    sample["table1_foreign_share_lt_0_1"] = sample["foreign_ag_share"].lt(0.10)

    table1_sample = sample.loc[sample["table1_foreign_share_lt_0_1"]].copy()
    _log_count("Table 1 comparison subset (<0.10 foreign share)", table1_sample)
    _print_table1_summary(table1_sample)

    output_columns = [
        "cert",
        "year",
        "assets",
        "deposits",
        "net_loans_volume",
        "production_ag_volume",
        "farmland_ag_volume",
        "domestic_ag_volume",
        "foreign_ag_volume",
        "foreign_ag_share",
        "past_due_30_89_volume",
        "past_due_90_plus_volume",
        "nonaccrual_volume",
        "nonperforming_volume",
        "delinquent_volume",
        *rate_volume_pairs.keys(),
        "table1_foreign_share_lt_0_1",
    ]
    output = sample[output_columns].rename(columns={"cert": "CERT"})
    output = output.sort_values(["CERT", "year"], kind="stable").reset_index(drop=True)
    output.to_parquet(OUTPUT_PATH, index=False, compression="snappy")
    logging.info("Wrote %s bank-year rows to %s", f"{len(output):,}", OUTPUT_PATH)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate compact, deterministic raw inputs for the mock end-to-end run."""

from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "mock"
START_YEAR = 1990
END_YEAR = 2019
BANK_COUNT = 40
EXIT_YEARS = {
    0: 2001,
    5: 2005,
    10: 2009,
    15: 2012,
    20: 2015,
    25: 2017,
    30: 2018,
    35: 2019,
}
COUNTIES = (
    ("53001", "WA"),
    ("53003", "WA"),
    ("06001", "CA"),
    ("06013", "CA"),
    ("04001", "AZ"),
    ("04003", "AZ"),
    ("20001", "KS"),
    ("20003", "KS"),
    ("17001", "IL"),
    ("17003", "IL"),
    ("48001", "TX"),
    ("48003", "TX"),
)
STATE_CLIMATE = {"53": 0.5, "06": 3.0, "04": 5.0, "20": 1.0, "17": 0.0, "48": 4.0}
RIS_COLUMNS = (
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
)


def _county_indices(bank_index: int) -> list[int]:
    first = (bank_index * 5) % len(COUNTIES)
    if bank_index % 4 == 0:
        return [(bank_index // 4 * 5) % len(COUNTIES)]
    footprint_size = 3 if bank_index % 7 == 0 else 2
    return [(first + offset) % len(COUNTIES) for offset in range(footprint_size)]


def _write_ris() -> None:
    directory = OUTPUT_DIR / "ris1990-csv" / "ris1990"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "FTS1990.CSV.gz"
    bank_year_shocks = np.random.default_rng(2026).normal(
        size=(END_YEAR - START_YEAR + 1, BANK_COUNT)
    )
    with path.open("wb") as compressed_output:
        with gzip.GzipFile(
            filename="", fileobj=compressed_output, mode="wb", mtime=0
        ) as compressed:
            output = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
            _write_ris_rows(output, bank_year_shocks)
            output.flush()
            output.detach()


def _write_ris_rows(output: io.TextIOWrapper, bank_year_shocks: np.ndarray) -> None:
    writer = csv.DictWriter(output, fieldnames=RIS_COLUMNS)
    writer.writeheader()
    for year in range(START_YEAR, END_YEAR + 1):
        for bank_index in range(BANK_COUNT):
            if year > EXIT_YEARS.get(bank_index, END_YEAR):
                continue
            cert = str(10_000 + bank_index)
            base_loans = (8_000 + bank_index * 430) * (1 + 0.012 * (year - START_YEAR))
            cycle = np.sin((year - START_YEAR) * 0.71 + bank_index * 0.37)
            bank_cycle = np.sin((year - START_YEAR) * 0.43 + bank_index * 0.81)
            bank_shock = bank_year_shocks[year - START_YEAR, bank_index]
            for quarter in range(1, 5):
                loans = base_loans * (1 + quarter * 0.002)
                delinquency = (
                    0.018
                    + bank_index * 0.00015
                    + cycle * 0.002
                    + bank_cycle * 0.003
                    + bank_shock * 0.008
                )
                past_due_30_89 = round(loans * (0.008 + delinquency * 0.2))
                past_due_90_plus = round(loans * (0.004 + delinquency * 0.1))
                nonaccrual = round(loans * (0.009 + delinquency * 0.3))
                domestic = round(loans * 0.98)
                foreign = round(loans * 0.02)
                day = 31 if quarter in (1, 4) else 30
                values = {
                    "CERT": cert,
                    "REPDTE": f"{year}{quarter * 3:02d}{day:02d}",
                    "ASSET": round(loans * 5.5),
                    "DEP": round(loans * 4.2),
                    "LNLSNET": round(loans * 2.8),
                    "LNAG": round(loans),
                    "LNAGDOM": domestic,
                    "LNAGFOR": foreign,
                    "LNREAG": round(loans * (0.42 + bank_index * 0.001)),
                    "P3AG": past_due_30_89,
                    "P3AGSM": past_due_30_89,
                    "P9AG": past_due_90_plus,
                    "P9AGSM": past_due_90_plus,
                    "NAAG": nonaccrual,
                    "NAAGSM": nonaccrual,
                }
                writer.writerow(values)


def _write_sod() -> None:
    sod_dir = OUTPUT_DIR / "sod"
    sod_dir.mkdir(parents=True, exist_ok=True)
    for year in range(1994, END_YEAR + 1):
        rows = []
        for bank_index in range(BANK_COUNT):
            cert = str(10_000 + bank_index)
            branch_number = 0
            for county_index in _county_indices(bank_index):
                fips, state = COUNTIES[county_index]
                branch_count = 1 + (bank_index + county_index) % 3
                for _ in range(branch_count):
                    rows.append(
                        {
                            "CERT": cert,
                            "YEAR": year,
                            "BRNUM": branch_number + 1,
                            "UNINUMBR": 100_000 + bank_index * 10 + branch_number,
                            "STALPBR": state,
                            "STCNTYBR": fips,
                            "BRSERTYP": 11,
                            "DEPSUMBR": 100_000
                            + bank_index * 1_500
                            + branch_number * 20_000,
                        }
                    )
                    branch_number += 1
        pd.DataFrame(rows).to_csv(
            sod_dir / f"sod_{year}.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
        )


def _write_bea() -> None:
    rows = []
    for county_index, (fips, _) in enumerate(COUNTIES):
        row = {
            "GeoFIPS": fips,
            "GeoName": f"Synthetic County {county_index + 1}",
            "Region": "Synthetic",
            "TableName": "CAGDP2",
            "LineCode": 3,
            "Description": "Agriculture, forestry, fishing, and hunting",
            "Unit": "Thousands of dollars",
        }
        row.update(
            {
                str(year): 20_000 + county_index * 1_700 + (year - 2001) * 250
                for year in range(2001, END_YEAR + 1)
            }
        )
        rows.append(row)
    bea_dir = OUTPUT_DIR / "bea"
    bea_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        bea_dir / "CAGDP2_mock.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
    )


def _write_monthly_weather() -> None:
    rows = []
    rng = np.random.default_rng(481)
    county_year_shocks = rng.normal(size=(END_YEAR - START_YEAR + 1, len(COUNTIES), 4))
    for year in range(START_YEAR, END_YEAR + 1):
        year_cycle = np.sin((year - START_YEAR) * 0.83)
        for county_index, (fips, _) in enumerate(COUNTIES):
            climate = STATE_CLIMATE[fips[:2]]
            shocks = county_year_shocks[year - START_YEAR, county_index]
            for month in range(1, 13):
                warm_season = np.cos(2 * np.pi * (month - 7) / 12)
                rows.append(
                    {
                        "fips": fips,
                        "year": year,
                        "month": month,
                        "ag_grid_cells": 1,
                        "precipitation_mm": round(
                            42
                            + 14 * np.cos(2 * np.pi * (month - 1) / 12)
                            + county_index * 1.3
                            + 3 * year_cycle
                            + 5 * shocks[0],
                            4,
                        ),
                        "gdd_10_30": round(
                            24
                            + climate * 1.5
                            + 13 * warm_season
                            + county_index * 0.35
                            + 2.5 * year_cycle
                            + 3 * shocks[1],
                            4,
                        ),
                        "edd_30_60": round(
                            max(
                                0.2,
                                climate * 0.6
                                + 2.5 * warm_season
                                + county_index * 0.1
                                + 1.2 * year_cycle
                                + 2 * shocks[2],
                            ),
                            4,
                        ),
                        "tmax_mean_c": round(
                            17
                            + climate
                            + 10 * warm_season
                            + county_index * 0.15
                            + 1.4 * year_cycle
                            + 2 * shocks[3],
                            4,
                        ),
                        "tmax_valid_cell_days": 30,
                        "temperature_valid_days": 30,
                    }
                )
    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "county_weather_monthly.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_ris()
    _write_sod()
    _write_bea()
    _write_monthly_weather()
    total_bytes = sum(
        path.stat().st_size for path in OUTPUT_DIR.rglob("*") if path.is_file()
    )
    print(f"Generated mock raw inputs under {OUTPUT_DIR} ({total_bytes:,} bytes).")


if __name__ == "__main__":
    main()

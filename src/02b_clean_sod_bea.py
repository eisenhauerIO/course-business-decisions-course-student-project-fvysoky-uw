#!/usr/bin/env python3
"""Build bank-year-county SOD and agricultural-GDP exposure weights."""

from __future__ import annotations

import argparse
import logging
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEA_DIR = PROJECT_ROOT / "data" / "raw" / "bea"
SOD_DIR = PROJECT_ROOT / "data" / "raw" / "sod"
RIS_PATH = PROJECT_ROOT / "data" / "processed" / "fdic_ris_1990_2019.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
WEIGHTS_PATH = OUTPUT_DIR / "bank_county_weights_1990_2019.parquet"
GDP_PATH = OUTPUT_DIR / "bea_county_ag_gdp.parquet"

START_YEAR = 1990
SOD_START_YEAR = 1994
END_YEAR = 2019
GDP_START_YEAR = 2001
GDP_END_YEAR = 2019

SOD_COLUMNS = (
    "CERT",
    "YEAR",
    "BRNUM",
    "UNINUMBR",
    "STALPBR",
    "STCNTYBR",
    "BRSERTYP",
    "DEPSUMBR",
)
ELIGIBLE_BRANCH_TYPES = {11, 12, 24}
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
AGRICULTURE_DESCRIPTION = re.compile(
    r"Agriculture, forestry, fishing,? and hunting", flags=re.IGNORECASE
)


def _normalize_cert(values: pd.Series) -> pd.Series:
    cert = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    if cert.isna().any() or cert.eq("").any():
        raise ValueError("Bank CERT contains missing or empty values.")
    return cert


def _normalize_fips(values: pd.Series) -> pd.Series:
    fips = (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    return fips.where(fips.str.fullmatch(r"\d{5}", na=False))


def _valid_contiguous_county(fips: pd.Series) -> pd.Series:
    state_fips = fips.str.slice(0, 2)
    county_fips = fips.str.slice(2, 5)
    return (
        state_fips.isin(CONTIGUOUS_STATE_FIPS)
        & county_fips.ne("000")
        & fips.str.fullmatch(r"\d{5}", na=False)
    )


def _find_bea_file() -> Path:
    files = sorted(BEA_DIR.glob("CAGDP2*.csv*"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one CAGDP2 CSV under {BEA_DIR}, found {len(files)}."
        )
    return files[0]


def _clean_bea() -> pd.DataFrame:
    path = _find_bea_file()
    years = [str(year) for year in range(GDP_START_YEAR, GDP_END_YEAR + 1)]
    frame = pd.read_csv(path, dtype="string", encoding="latin-1")

    required = {"GeoFIPS", "LineCode", "Description", *years}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required BEA columns: {', '.join(sorted(missing))}"
        )

    description = frame["Description"].str.strip()
    agriculture = frame.loc[
        frame["LineCode"].str.strip().eq("3")
        & description.str.fullmatch(AGRICULTURE_DESCRIPTION, na=False)
    ].copy()
    if agriculture.empty:
        raise ValueError("No BEA agriculture records found at LineCode 3.")

    agriculture["fips"] = (
        agriculture["GeoFIPS"].str.strip().str.strip('"').str.strip().str.zfill(5)
    )
    agriculture = agriculture.loc[_valid_contiguous_county(agriculture["fips"])].copy()

    for year in years:
        agriculture[year] = pd.to_numeric(agriculture[year], errors="coerce")

    if agriculture["fips"].duplicated().any():
        duplicates = agriculture.loc[
            agriculture["fips"].duplicated(keep=False), "fips"
        ].unique()
        raise ValueError(
            "BEA agriculture records contain duplicate county FIPS: "
            f"{', '.join(duplicates[:10])}"
        )

    agriculture["ag_gdp_years"] = agriculture[years].notna().sum(axis=1)
    agriculture["ag_gdp_mean_2001_2019"] = agriculture[years].mean(axis=1)
    result = agriculture.loc[
        agriculture["ag_gdp_mean_2001_2019"].notna(),
        ["fips", "ag_gdp_mean_2001_2019", "ag_gdp_years"],
    ].copy()
    result["ag_gdp_mean_2001_2019"] = result["ag_gdp_mean_2001_2019"].astype("float64")
    result["ag_gdp_years"] = result["ag_gdp_years"].astype("int8")
    logging.info(
        "BEA agriculture GDP: %s contiguous counties from %s (LineCode 3)",
        f"{len(result):,}",
        path.name,
    )
    return result.sort_values("fips").reset_index(drop=True)


def _clean_sod_year(path: Path, year: int) -> pd.DataFrame:
    if path.name.lower().endswith((".csv", ".csv.gz")):
        frame = pd.read_csv(path, dtype="string", encoding="latin-1")
    else:
        frame = pd.read_parquet(path)
    missing = set(SOD_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required SOD columns: {', '.join(sorted(missing))}"
        )
    frame = frame.loc[:, SOD_COLUMNS].copy()

    observed_years = pd.to_numeric(frame["YEAR"], errors="coerce").dropna().unique()
    if len(observed_years) != 1 or observed_years[0] != year:
        raise ValueError(
            f"{path} should contain only YEAR={year}; found {observed_years.tolist()}."
        )

    frame["CERT"] = _normalize_cert(frame["CERT"])
    frame["fips"] = _normalize_fips(frame["STCNTYBR"])
    raw_branch_types = frame["BRSERTYP"]
    branch_types = pd.to_numeric(raw_branch_types, errors="coerce")
    invalid_branch_types = raw_branch_types.notna() & (
        branch_types.isna() | branch_types.mod(1).ne(0)
    )
    if branch_types.isna().any() or invalid_branch_types.any():
        raise ValueError(f"{path} contains missing or invalid BRSERTYP values.")
    frame["BRSERTYP"] = branch_types.astype("int64")
    raw_deposits = frame["DEPSUMBR"]
    frame["DEPSUMBR"] = pd.to_numeric(raw_deposits, errors="coerce")
    invalid_deposits = raw_deposits.notna() & frame["DEPSUMBR"].isna()
    if invalid_deposits.any():
        raise ValueError(f"{path} contains non-numeric DEPSUMBR values.")

    frame = frame.loc[frame["BRSERTYP"].isin(ELIGIBLE_BRANCH_TYPES)].copy()
    if frame.empty:
        raise ValueError(
            f"{path} contains no branches with an eligible BRSERTYP "
            f"({', '.join(map(str, sorted(ELIGIBLE_BRANCH_TYPES)))})"
        )

    contiguous = _valid_contiguous_county(frame["fips"])
    frame = frame.loc[contiguous].copy()
    if frame.empty:
        raise ValueError(f"{path} contains no contiguous-state county branches.")
    if frame["CERT"].isna().any():
        raise ValueError(f"{path} contains missing CERT values.")

    annual = (
        frame.groupby(["CERT", "fips"], as_index=False, sort=False)
        .agg(
            branch_count=("BRNUM", "size"),
            branch_deposits=("DEPSUMBR", lambda values: values.sum(min_count=1)),
        )
        .assign(year=year)
    )
    logging.info(
        "SOD %s: %s branches aggregated to %s bank-county rows",
        year,
        f"{len(frame):,}",
        f"{len(annual):,}",
    )
    return annual


def _load_sod() -> pd.DataFrame:
    annual_frames = []
    for year in range(SOD_START_YEAR, END_YEAR + 1):
        compressed_csv_path = SOD_DIR / f"sod_{year}.csv.gz"
        parquet_path = SOD_DIR / f"sod_{year}.parquet"
        csv_path = SOD_DIR / f"sod_{year}.csv"
        path = (
            compressed_csv_path
            if compressed_csv_path.exists()
            else csv_path
            if csv_path.exists()
            else parquet_path
        )
        if not path.exists():
            raise FileNotFoundError(
                f"Missing annual SOD file: expected {compressed_csv_path}, "
                f"{csv_path}, or {parquet_path}"
            )
        annual_frames.append(_clean_sod_year(path, year))
    return pd.concat(annual_frames, ignore_index=True)


def _backfill_pre_sod_years(annual: pd.DataFrame) -> pd.DataFrame:
    first_year = annual.groupby("CERT")["year"].transform("min")
    earliest_footprint = annual.loc[annual["year"].eq(first_year)].copy()
    backfill = pd.concat(
        [
            earliest_footprint.assign(year=year)
            for year in range(START_YEAR, SOD_START_YEAR)
        ],
        ignore_index=True,
    )
    logging.info(
        "Backfilled %s bank-county rows for 1990-1993 using each bank's earliest SOD footprint; "
        "the paper does not specify a pre-1994 rule",
        f"{len(backfill):,}",
    )
    return pd.concat([backfill, annual], ignore_index=True)


def _build_weights(annual: pd.DataFrame, county_gdp: pd.DataFrame) -> pd.DataFrame:
    weights = annual.merge(county_gdp, on="fips", how="left", validate="many_to_one")
    weights["p_ict"] = weights["branch_count"] / weights.groupby(["CERT", "year"])[
        "branch_count"
    ].transform("sum")

    eligible_gdp = weights["ag_gdp_mean_2001_2019"].where(
        weights["ag_gdp_mean_2001_2019"].gt(0), 0
    )
    gdp_totals = eligible_gdp.groupby([weights["CERT"], weights["year"]]).transform(
        "sum"
    )
    no_usable_gdp = gdp_totals.eq(0)
    weights["g_ict"] = eligible_gdp / gdp_totals.mask(no_usable_gdp)
    weights["g_ict"] = weights["g_ict"].fillna(weights["p_ict"])
    weights["g_ict_branch_share_fallback"] = no_usable_gdp

    product_weights = weights["p_ict"] * weights["g_ict"]
    product_totals = product_weights.groupby(
        [weights["CERT"], weights["year"]]
    ).transform("sum")
    weights["w_ict"] = product_weights / product_totals
    weights["w_ict"] = weights["w_ict"].where(~no_usable_gdp, weights["p_ict"])

    p_sums = weights.groupby(["CERT", "year"])["p_ict"].sum()
    g_sums = weights.groupby(["CERT", "year"])["g_ict"].sum()
    w_sums = weights.groupby(["CERT", "year"])["w_ict"].sum()
    if not np.allclose(p_sums.to_numpy(), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Branch-share weights do not sum to 1 for every bank-year.")
    if not np.allclose(g_sums.to_numpy(), 1.0, atol=1e-10, rtol=0):
        raise ValueError(
            "Agricultural-GDP weights do not sum to 1 for every bank-year."
        )
    if not np.allclose(w_sums.to_numpy(), 1.0, atol=1e-10, rtol=0):
        raise ValueError(
            "Combined exposure weights do not sum to 1 for every bank-year."
        )

    missing_gdp = weights["ag_gdp_mean_2001_2019"].isna().sum()
    fallback_bank_years = weights.loc[
        weights["g_ict_branch_share_fallback"], ["CERT", "year"]
    ].drop_duplicates()
    if missing_gdp or not fallback_bank_years.empty:
        logging.warning(
            "%s bank-year-county rows lack BEA county GDP; GDP weights are "
            "normalized over observed positive-GDP counties, with branch-share "
            "fallback for %s bank-years that have no usable county GDP",
            f"{missing_gdp:,}",
            f"{len(fallback_bank_years):,}",
        )
    return weights.sort_values(["CERT", "year", "fips"]).reset_index(drop=True)


def _match_rate(weights: pd.DataFrame) -> tuple[int, int, float]:
    if not RIS_PATH.exists():
        raise FileNotFoundError(f"Missing processed RIS panel: {RIS_PATH}")
    ris = pd.read_parquet(RIS_PATH, columns=["CERT", "year"])
    ris["CERT"] = _normalize_cert(ris["CERT"])
    ris_pairs = ris[["CERT", "year"]].drop_duplicates()
    weight_pairs = weights[["CERT", "year"]].drop_duplicates()
    matched = ris_pairs.merge(weight_pairs, on=["CERT", "year"], how="inner")
    rate = len(matched) / len(ris_pairs) if len(ris_pairs) else float("nan")
    return len(matched), len(ris_pairs), rate


def _save_parquet(frame: pd.DataFrame, path: Path) -> None:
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


def main() -> None:
    global BEA_DIR, GDP_END_YEAR, GDP_START_YEAR, OUTPUT_DIR
    global RIS_PATH, SOD_DIR, SOD_START_YEAR, START_YEAR, END_YEAR
    global WEIGHTS_PATH, GDP_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bea-dir", type=Path, default=BEA_DIR)
    parser.add_argument("--sod-dir", type=Path, default=SOD_DIR)
    parser.add_argument("--ris-path", type=Path, default=RIS_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--sod-start-year", type=int, default=SOD_START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    parser.add_argument("--gdp-start-year", type=int, default=GDP_START_YEAR)
    parser.add_argument("--gdp-end-year", type=int, default=GDP_END_YEAR)
    args = parser.parse_args()
    if not args.start_year <= args.sod_start_year <= args.end_year:
        parser.error("Years must satisfy start-year <= sod-start-year <= end-year.")
    if args.gdp_start_year > args.gdp_end_year:
        parser.error("--gdp-start-year must be no later than --gdp-end-year.")
    BEA_DIR = args.bea_dir
    SOD_DIR = args.sod_dir
    RIS_PATH = args.ris_path
    OUTPUT_DIR = args.output_dir
    START_YEAR = args.start_year
    SOD_START_YEAR = args.sod_start_year
    END_YEAR = args.end_year
    GDP_START_YEAR = args.gdp_start_year
    GDP_END_YEAR = args.gdp_end_year
    WEIGHTS_PATH = OUTPUT_DIR / "bank_county_weights_1990_2019.parquet"
    GDP_PATH = OUTPUT_DIR / "bea_county_ag_gdp.parquet"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    county_gdp = _clean_bea()
    annual = _load_sod()
    annual = _backfill_pre_sod_years(annual)
    weights = _build_weights(annual, county_gdp)
    matched, ris_count, rate = _match_rate(weights)

    _save_parquet(county_gdp, GDP_PATH)
    _save_parquet(
        weights[
            [
                "CERT",
                "year",
                "fips",
                "branch_count",
                "branch_deposits",
                "ag_gdp_mean_2001_2019",
                "p_ict",
                "g_ict",
                "w_ict",
                "g_ict_branch_share_fallback",
            ]
        ],
        WEIGHTS_PATH,
    )

    print(f"Unique banks: {weights['CERT'].nunique():,}")
    print(f"Unique counties: {weights['fips'].nunique():,}")
    print(f"Bank-years: {weights[['CERT', 'year']].drop_duplicates().shape[0]:,}")
    print(f"RIS bank-year match rate: {matched:,}/{ris_count:,} ({rate:.2%})")
    print(f"Saved weights: {WEIGHTS_PATH}")
    print(f"Saved county agriculture GDP: {GDP_PATH}")


if __name__ == "__main__":
    main()

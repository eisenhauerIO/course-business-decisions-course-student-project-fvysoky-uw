#!/usr/bin/env python3
"""Build county PRISM weather and bank-year exposure panels for 1990-2019.

The script downloads daily PRISM tmin/tmax and monthly precipitation only as
needed for each year. Supply the NLCD 2016 land-cover GeoTIFF at
``data/raw/prism/nlcd_2016_landcover.tif`` or pass ``--nlcd-path``. Daily ZIPs
are temporary and GeoTIFFs are read in-place; compact year-level Parquet files
make the run resumable.

The paper specifies double-sine interpolation at 15-minute intervals but
does not state the times of daily minima and maxima. This implementation uses
06:00 for the minimum and 15:00 for the maximum, with the following day's
minimum closing the nighttime curve.
"""

from __future__ import annotations

import argparse
import calendar
import logging
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "prism"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "prism_weather"
WEIGHTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bank_county_weights_1990_2019.parquet"
)
DEFAULT_NLCD_PATH = RAW_DIR / "nlcd_2016_landcover.tif"
COUNTY_ZIP_PATH = RAW_DIR / "tl_2019_us_county.zip"

PRISM_ROOT = "https://data.prism.oregonstate.edu/time_series/us/an/4km"
COUNTY_URL = "https://www2.census.gov/geo/tiger/TIGER2019/COUNTY/tl_2019_us_county.zip"

START_YEAR = 1990
END_YEAR = 2019
MONTHS_TO_PROCESS = tuple(range(1, 13))
SEASONS = {
    "jan_dec": tuple(range(1, 13)),
    "apr_sep": tuple(range(4, 10)),
    "jul_sep": tuple(range(7, 10)),
    "jan_mar": tuple(range(1, 4)),
}
AGRICULTURE_NLCD_CODES = (71, 81, 82)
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

PAGE_TIMEOUT = 120
MAX_ATTEMPTS = 4
CELL_CHUNK_SIZE = 32_768
SAMPLES_PER_DAY = 96
MINIMUM_HOUR = 6.0
MAXIMUM_HOUR = 15.0


@dataclass(frozen=True)
class RasterGrid:
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]
    crs: str


@dataclass
class SpatialLookup:
    county_index: np.ndarray
    fips: list[str]
    agricultural_cells: np.ndarray
    grid: RasterGrid


@dataclass
class DailyRaster:
    tmin: np.ndarray
    tmax: np.ndarray
    grid: RasterGrid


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


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    last_error: Exception | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}_",
            suffix=".download",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        request = urllib.request.Request(
            url, headers={"User-Agent": "heat-shocks-replication/1.0"}
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(request, timeout=PAGE_TIMEOUT) as response:
                    with temporary_path.open("wb") as output:
                        shutil.copyfileobj(response, output)
                temporary_path.replace(destination)
                return
            except urllib.error.HTTPError as error:
                if error.code != 429 and error.code < 500:
                    raise
                last_error = error
            except (urllib.error.URLError, TimeoutError) as error:
                last_error = error

            if attempt < MAX_ATTEMPTS:
                delay = min(2**attempt, 8)
                logging.warning(
                    "Download failed (%s, attempt %s/%s): %s; retrying in %s seconds",
                    url,
                    attempt,
                    MAX_ATTEMPTS,
                    last_error,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Download failed after {MAX_ATTEMPTS} attempts: {url}"
        ) from last_error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _grid_from_dataset(dataset: Any) -> RasterGrid:
    if dataset.crs is None:
        raise ValueError(f"Raster has no CRS: {dataset.name}")
    return RasterGrid(
        width=dataset.width,
        height=dataset.height,
        transform=tuple(dataset.transform.to_gdal()),
        crs=dataset.crs.to_string(),
    )


def _validate_grid(actual: RasterGrid, expected: RasterGrid, source: str) -> None:
    if actual != expected:
        raise ValueError(
            f"PRISM raster grid does not match the reference grid: {source}"
        )


def _prism_url(variable: str, period: date, frequency: str) -> str:
    if frequency == "daily":
        stamp = period.strftime("%Y%m%d")
    elif frequency == "monthly":
        stamp = period.strftime("%Y%m")
    else:
        raise ValueError(f"Unsupported PRISM frequency: {frequency}")
    filename = f"prism_{variable}_us_25m_{stamp}.zip"
    return f"{PRISM_ROOT}/{variable}/{frequency}/{period.year}/{filename}"


def _read_prism_raster(
    variable: str,
    period: date,
    frequency: str,
    temporary_directory: Path,
) -> tuple[np.ndarray, RasterGrid]:
    import rasterio

    zip_path = temporary_directory / f"{variable}_{period:%Y%m%d}.zip"
    _download(_prism_url(variable, period, frequency), zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        tif_members = [
            member
            for member in archive.namelist()
            if member.lower().endswith(".tif") and Path(member).name == member
        ]
        if len(tif_members) != 1:
            raise ValueError(
                f"Expected one GeoTIFF in {zip_path.name}; found {tif_members}."
            )
        tif_member = tif_members[0]
        virtual_path = f"/vsizip/{zip_path}/{tif_member}"
        with rasterio.open(virtual_path) as dataset:
            grid = _grid_from_dataset(dataset)
            masked = dataset.read(1, masked=True).astype(np.float32)
            values = masked.filled(np.nan)
    return values, grid


def _read_daily_pair(period: date) -> DailyRaster:
    with tempfile.TemporaryDirectory(prefix="prism-day-", dir=RAW_DIR) as directory:
        temporary_directory = Path(directory)
        tmin, tmin_grid = _read_prism_raster(
            "tmin", period, "daily", temporary_directory
        )
        tmax, tmax_grid = _read_prism_raster(
            "tmax", period, "daily", temporary_directory
        )
    _validate_grid(tmax_grid, tmin_grid, f"tmax {period:%Y-%m-%d}")
    return DailyRaster(tmin=tmin, tmax=tmax, grid=tmin_grid)


def _read_monthly_precipitation(period: date, grid: RasterGrid) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="prism-month-", dir=RAW_DIR) as directory:
        values, actual_grid = _read_prism_raster(
            "ppt", period, "monthly", Path(directory)
        )
    _validate_grid(actual_grid, grid, f"ppt {period:%Y-%m}")
    return values


def _build_spatial_lookup(
    nlcd_path: Path, county_zip_path: Path, grid: RasterGrid
) -> SpatialLookup:
    """Map PRISM cells to counties and use each cell's modal NLCD class."""
    import geopandas as gpd
    import rasterio
    from affine import Affine
    from rasterio.features import rasterize
    from rasterio.warp import Resampling, reproject

    counties = gpd.read_file(f"zip://{county_zip_path}")
    required = {"STATEFP", "COUNTYFP", "geometry"}
    missing = required - set(counties.columns)
    if missing:
        raise ValueError(
            f"Census county file is missing columns: {', '.join(sorted(missing))}"
        )
    if counties.crs is None:
        raise ValueError("Census county boundaries have no CRS.")

    counties["STATEFP"] = counties["STATEFP"].astype("string").str.zfill(2)
    counties = counties.loc[counties["STATEFP"].isin(CONTIGUOUS_STATE_FIPS)].copy()
    counties["fips"] = counties["STATEFP"] + counties["COUNTYFP"].astype(
        "string"
    ).str.zfill(3)
    counties = counties.sort_values("fips").reset_index(drop=True)
    if counties["fips"].duplicated().any():
        raise ValueError("Census county boundaries contain duplicate county FIPS.")
    counties = counties.to_crs(grid.crs)

    county_index = rasterize(
        (
            (geometry, index)
            for index, geometry in enumerate(counties.geometry)
            if geometry is not None and not geometry.is_empty
        ),
        out_shape=(grid.height, grid.width),
        transform=Affine.from_gdal(*grid.transform),
        fill=-1,
        dtype="int32",
    )

    with rasterio.open(nlcd_path) as nlcd:
        if nlcd.crs is None:
            raise ValueError(f"NLCD raster has no CRS: {nlcd_path}")
        coarse_landcover = np.zeros((grid.height, grid.width), dtype=np.uint8)
        reproject(
            source=rasterio.band(nlcd, 1),
            destination=coarse_landcover,
            src_transform=nlcd.transform,
            src_crs=nlcd.crs,
            src_nodata=nlcd.nodata,
            dst_transform=Affine.from_gdal(*grid.transform),
            dst_crs=grid.crs,
            dst_nodata=0,
            resampling=Resampling.mode,
        )

    agricultural = np.isin(coarse_landcover, AGRICULTURE_NLCD_CODES)
    county_index[~agricultural] = -1
    county_count = len(counties)
    agricultural_cells = np.bincount(
        county_index[county_index >= 0], minlength=county_count
    )
    empty_counties = counties.loc[agricultural_cells == 0, "fips"].tolist()
    if empty_counties:
        logging.warning(
            "%s contiguous counties have no PRISM grid cell classified as "
            "agricultural land; weather will be missing for those counties.",
            len(empty_counties),
        )
    return SpatialLookup(
        county_index=county_index,
        fips=counties["fips"].tolist(),
        agricultural_cells=agricultural_cells,
        grid=grid,
    )


def _temperature_samples(
    previous_tmax: np.ndarray,
    current_tmin: np.ndarray,
    current_tmax: np.ndarray,
    next_tmin: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    times = (np.arange(SAMPLES_PER_DAY, dtype=np.float64) + 0.5) / 4
    before_sunrise = times < MINIMUM_HOUR
    daytime = (times >= MINIMUM_HOUR) & (times < MAXIMUM_HOUR)
    after_maximum = times >= MAXIMUM_HOUR
    before_sunrise_u = (times[before_sunrise] + 9) / 15
    daytime_u = (times[daytime] - MINIMUM_HOUR) / (MAXIMUM_HOUR - MINIMUM_HOUR)
    after_maximum_u = (times[after_maximum] - MAXIMUM_HOUR) / 15
    return (
        (
            current_tmin,
            previous_tmax,
            0.5 * (1 + np.cos(np.pi * before_sunrise_u)),
        ),
        (
            current_tmin,
            current_tmax,
            0.5 * (1 - np.cos(np.pi * daytime_u)),
        ),
        (
            next_tmin,
            current_tmax,
            0.5 * (1 + np.cos(np.pi * after_maximum_u)),
        ),
    )


def _degree_days_from_samples(
    samples: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    cell_count = samples[0].shape[0]
    gdd = np.zeros(cell_count, dtype=np.float64)
    edd = np.zeros(cell_count, dtype=np.float64)
    for temperatures in samples:
        bins = np.floor(temperatures)
        gdd_bins = np.where(bins >= 10, np.minimum(bins, 29) - 9, 0)
        edd_bins = np.where(bins >= 30, np.minimum(bins, 59) - 29, 0)
        gdd += gdd_bins.sum(axis=1) / SAMPLES_PER_DAY
        edd += edd_bins.sum(axis=1) / SAMPLES_PER_DAY
    return gdd, edd


def _sample_temperature_chunk(
    previous_tmax: np.ndarray,
    current_tmin: np.ndarray,
    current_tmax: np.ndarray,
    next_tmin: np.ndarray,
) -> tuple[np.ndarray, ...]:
    return tuple(
        low[:, None] + (high - low)[:, None] * factors[None, :]
        for low, high, factors in _temperature_samples(
            previous_tmax, current_tmin, current_tmax, next_tmin
        )
    )


def _daily_county_exposure(
    previous: DailyRaster,
    current: DailyRaster,
    following: DailyRaster,
    lookup: SpatialLookup,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _validate_grid(previous.grid, lookup.grid, "previous-day temperature")
    _validate_grid(current.grid, lookup.grid, "current-day temperature")
    _validate_grid(following.grid, lookup.grid, "following-day temperature")

    county_count = len(lookup.fips)
    gdd_total = np.zeros(county_count, dtype=np.float64)
    edd_total = np.zeros(county_count, dtype=np.float64)
    tmax_total = np.zeros(county_count, dtype=np.float64)
    valid_cells = np.zeros(county_count, dtype=np.int64)

    county_flat = lookup.county_index.ravel()
    previous_tmax = previous.tmax.ravel()
    current_tmin = current.tmin.ravel()
    current_tmax = current.tmax.ravel()
    next_tmin = following.tmin.ravel()

    for start in range(0, county_flat.size, CELL_CHUNK_SIZE):
        stop = min(start + CELL_CHUNK_SIZE, county_flat.size)
        county_ids = county_flat[start:stop]
        tmin_values = current_tmin[start:stop]
        tmax_values = current_tmax[start:stop]
        prior_max = previous_tmax[start:stop]
        following_min = next_tmin[start:stop]
        valid = (
            (county_ids >= 0)
            & np.isfinite(tmin_values)
            & np.isfinite(tmax_values)
            & np.isfinite(prior_max)
            & np.isfinite(following_min)
        )
        if not valid.any():
            continue

        low_values = tmin_values[valid]
        high_values = tmax_values[valid]
        sample_segments = _sample_temperature_chunk(
            prior_max[valid],
            low_values,
            high_values,
            following_min[valid],
        )
        gdd_cells, edd_cells = _degree_days_from_samples(sample_segments)
        selected_counties = county_ids[valid]
        gdd_total += np.bincount(
            selected_counties, weights=gdd_cells, minlength=county_count
        )
        edd_total += np.bincount(
            selected_counties, weights=edd_cells, minlength=county_count
        )
        tmax_total += np.bincount(
            selected_counties, weights=high_values, minlength=county_count
        )
        valid_cells += np.bincount(selected_counties, minlength=county_count)

    return gdd_total, edd_total, tmax_total, valid_cells


def _county_monthly_precipitation(
    precipitation: np.ndarray, lookup: SpatialLookup
) -> tuple[np.ndarray, np.ndarray]:
    county_ids = lookup.county_index.ravel()
    values = precipitation.ravel()
    valid = (county_ids >= 0) & np.isfinite(values)
    county_count = len(lookup.fips)
    totals = np.bincount(
        county_ids[valid], weights=values[valid], minlength=county_count
    )
    counts = np.bincount(county_ids[valid], minlength=county_count)
    means = np.divide(
        totals,
        counts,
        out=np.full(county_count, np.nan, dtype=np.float64),
        where=counts > 0,
    )
    return means, counts


def _empty_month_accumulator(county_count: int) -> dict[str, np.ndarray]:
    return {
        "gdd_sum": np.zeros(county_count, dtype=np.float64),
        "edd_sum": np.zeros(county_count, dtype=np.float64),
        "tmax_sum": np.zeros(county_count, dtype=np.float64),
        "tmax_cells": np.zeros(county_count, dtype=np.int64),
        "days_with_weather": np.zeros(county_count, dtype=np.int16),
    }


def _process_year(
    year: int,
    nlcd_path: Path,
    county_zip_path: Path,
    weights: pd.DataFrame,
    lookup: SpatialLookup | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SpatialLookup]:
    first_month_day = date(year, MONTHS_TO_PROCESS[0], 1)
    last_month_day = date(
        year,
        MONTHS_TO_PROCESS[-1],
        calendar.monthrange(year, MONTHS_TO_PROCESS[-1])[1],
    )
    first_download_day = first_month_day - timedelta(days=1)
    last_download_day = last_month_day + timedelta(days=1)

    first = _read_daily_pair(first_download_day)
    if lookup is None:
        lookup = _build_spatial_lookup(nlcd_path, county_zip_path, first.grid)
    else:
        _validate_grid(first.grid, lookup.grid, f"tmin {first_download_day:%Y-%m-%d}")
    cache: dict[date, DailyRaster] = {first_download_day: first}
    monthly_accumulators = {
        month: _empty_month_accumulator(len(lookup.fips)) for month in MONTHS_TO_PROCESS
    }

    download_day = first_download_day + timedelta(days=1)
    while download_day <= last_download_day:
        cache[download_day] = _read_daily_pair(download_day)
        exposure_day = download_day - timedelta(days=1)
        if first_month_day <= exposure_day <= last_month_day:
            previous = cache[exposure_day - timedelta(days=1)]
            current = cache[exposure_day]
            following = cache[exposure_day + timedelta(days=1)]
            gdd, edd, tmax, counts = _daily_county_exposure(
                previous, current, following, lookup
            )
            accumulator = monthly_accumulators[exposure_day.month]
            valid = counts > 0
            accumulator["gdd_sum"][valid] += gdd[valid] / counts[valid]
            accumulator["edd_sum"][valid] += edd[valid] / counts[valid]
            accumulator["tmax_sum"] += tmax
            accumulator["tmax_cells"] += counts
            accumulator["days_with_weather"][valid] += 1

        cache.pop(exposure_day - timedelta(days=1), None)
        download_day += timedelta(days=1)

    monthly_precipitation: dict[int, np.ndarray] = {}
    for month in MONTHS_TO_PROCESS:
        period = date(year, month, 1)
        precipitation = _read_monthly_precipitation(period, lookup.grid)
        county_precipitation, _ = _county_monthly_precipitation(precipitation, lookup)
        monthly_precipitation[month] = county_precipitation

    monthly_frames = []
    for month in MONTHS_TO_PROCESS:
        accumulator = monthly_accumulators[month]
        tmax_mean = np.divide(
            accumulator["tmax_sum"],
            accumulator["tmax_cells"],
            out=np.full(len(lookup.fips), np.nan, dtype=np.float64),
            where=accumulator["tmax_cells"] > 0,
        )
        frame = pd.DataFrame(
            {
                "fips": lookup.fips,
                "year": year,
                "month": month,
                "ag_grid_cells": lookup.agricultural_cells,
                "precipitation_mm": monthly_precipitation[month],
                "gdd_10_30": accumulator["gdd_sum"],
                "edd_30_60": accumulator["edd_sum"],
                "tmax_mean_c": tmax_mean,
                "tmax_valid_cell_days": accumulator["tmax_cells"],
                "temperature_valid_days": accumulator["days_with_weather"],
            }
        )
        empty_counties = frame["ag_grid_cells"].eq(0)
        frame.loc[
            empty_counties,
            ["precipitation_mm", "gdd_10_30", "edd_30_60", "tmax_mean_c"],
        ] = np.nan
        monthly_frames.append(frame)

        logging.info("Year %s month %02d processed", year, month)

    monthly = pd.concat(monthly_frames, ignore_index=True)
    seasonal = _aggregate_county_seasons(monthly)
    bank_weather = _aggregate_bank_weather(seasonal, weights, year)
    return monthly, seasonal, bank_weather, lookup


def _aggregate_county_seasons(monthly: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for season, months in SEASONS.items():
        subset = monthly.loc[monthly["month"].isin(months)].copy()
        grouped = subset.groupby(["fips", "year"])
        observed_months = grouped["month"].nunique()
        row_counts = grouped.size()
        agricultural_cells = grouped["ag_grid_cells"].first()
        eligible = agricultural_cells.gt(0)
        incomplete = eligible & (
            observed_months.ne(len(months)) | row_counts.ne(len(months))
        )
        if incomplete.any():
            missing = incomplete[incomplete].index.get_level_values("fips")[:10]
            raise ValueError(
                f"Season {season} has incomplete months for counties with "
                f"agricultural cells: {', '.join(missing)}"
            )

        subset["tmax_cell_day_total"] = (
            subset["tmax_mean_c"] * subset["tmax_valid_cell_days"]
        )
        seasonal = subset.groupby(["fips", "year"], as_index=False).agg(
            precipitation_mm=(
                "precipitation_mm",
                lambda values: values.sum(min_count=len(months)),
            ),
            gdd_10_30=("gdd_10_30", lambda values: values.sum(min_count=len(months))),
            edd_30_60=("edd_30_60", lambda values: values.sum(min_count=len(months))),
            tmax_cell_day_total=("tmax_cell_day_total", "sum"),
            tmax_valid_cell_days=("tmax_valid_cell_days", "sum"),
            ag_grid_cells=("ag_grid_cells", "first"),
        )
        seasonal["tmax_mean_c"] = np.divide(
            seasonal["tmax_cell_day_total"],
            seasonal["tmax_valid_cell_days"],
            out=np.full(len(seasonal), np.nan, dtype=np.float64),
            where=seasonal["tmax_valid_cell_days"].gt(0),
        )
        seasonal = seasonal.drop(columns="tmax_cell_day_total")
        seasonal["season"] = season
        weather_columns = [
            "precipitation_mm",
            "gdd_10_30",
            "edd_30_60",
            "tmax_mean_c",
        ]
        incomplete_weather = seasonal["ag_grid_cells"].gt(0) & seasonal[
            weather_columns
        ].isna().any(axis=1)
        if incomplete_weather.any():
            missing = seasonal.loc[incomplete_weather, "fips"].head(10)
            raise ValueError(
                f"Season {season} has counties with agricultural cells but "
                f"incomplete weather data: {', '.join(missing)}"
            )
        zero_cells = seasonal["ag_grid_cells"].eq(0)
        seasonal.loc[zero_cells, weather_columns] = np.nan
        frames.append(seasonal)
    return pd.concat(frames, ignore_index=True)


def _aggregate_bank_weather(
    seasonal: pd.DataFrame, weights: pd.DataFrame, year: int
) -> pd.DataFrame:
    year_weights = weights.loc[weights["year"].eq(year)].copy()
    if year_weights.empty:
        raise ValueError(f"No bank-county weights available for {year}.")

    output_frames = []
    weather_columns = (
        "precipitation_mm",
        "gdd_10_30",
        "edd_30_60",
        "tmax_mean_c",
    )
    for season in SEASONS:
        county_weather = seasonal.loc[seasonal["season"].eq(season)]
        merged = year_weights.merge(
            county_weather,
            on=["fips", "year"],
            how="left",
            validate="many_to_one",
            indicator=True,
        )
        missing_records = merged["_merge"].ne("both")
        if missing_records.any():
            rows = merged.loc[missing_records, ["CERT", "fips"]].head(10)
            logging.warning(
                "%s bank-county rows have no %s county weather record in %s "
                "and will be treated as missing weather; examples: %s",
                int(missing_records.sum()),
                season,
                year,
                rows.to_dict(orient="records"),
            )
            merged.loc[missing_records, list(weather_columns)] = np.nan

        weather_valid = merged[list(weather_columns)].notna().all(axis=1)
        merged["observed_w_ict"] = merged["w_ict"].where(weather_valid, 0.0)
        for column in weather_columns:
            merged[f"weighted_{column}"] = merged[column] * merged["observed_w_ict"]
        bank = merged.groupby(["CERT", "year"], as_index=False).agg(
            observed_w_ict=("observed_w_ict", "sum"),
            **{
                column: (
                    f"weighted_{column}",
                    lambda values: values.sum(min_count=1),
                )
                for column in weather_columns
            },
        )
        for column in weather_columns:
            bank[column] = bank[column] / bank["observed_w_ict"].replace(0, np.nan)
        bank = bank.drop(columns="observed_w_ict")
        bank["precipitation_mm_sq"] = bank["precipitation_mm"] ** 2
        bank["season"] = season
        output_frames.append(bank)
    return pd.concat(output_frames, ignore_index=True)


def _normalize_fips(values: pd.Series) -> pd.Series:
    fips = (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )
    if not fips.str.fullmatch(r"\d{5}", na=False).all():
        raise ValueError("Weather exposure weights contain invalid county FIPS.")
    return fips


def _load_weights(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage 2b bank-county weights: {path}")
    weights = pd.read_parquet(path)
    if "w_ict" in weights:
        weight_column = "w_ict"
    elif "p_ict" in weights:
        weight_column = "p_ict"
        logging.warning(
            "Stage 2b weights have no w_ict column; using p_ict branch-share weights."
        )
    else:
        raise ValueError("Bank-county weights must contain w_ict or p_ict.")
    weights = weights.loc[:, ["CERT", "year", "fips", weight_column]].rename(
        columns={weight_column: "w_ict"}
    )
    weights["CERT"] = (
        weights["CERT"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    if weights["CERT"].isna().any() or weights["CERT"].eq("").any():
        raise ValueError("Bank-county weights contain missing CERT identifiers.")
    weights["fips"] = _normalize_fips(weights["fips"])
    weights["year"] = pd.to_numeric(weights["year"], errors="raise").astype(int)
    weights["w_ict"] = pd.to_numeric(weights["w_ict"], errors="raise")
    if weights["w_ict"].isna().any() or weights["w_ict"].lt(0).any():
        raise ValueError(
            "Bank-county exposure weights contain missing or negative values."
        )
    if weights.duplicated(["CERT", "year", "fips"]).any():
        raise ValueError("Bank-county weights contain duplicate bank-year-county rows.")

    sums = weights.groupby(["CERT", "year"])["w_ict"].sum()
    if not np.allclose(sums.to_numpy(), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Exposure weights do not sum to one for every bank-year.")
    return weights


def _year_paths(year: int) -> tuple[Path, Path, Path]:
    yearly_dir = OUTPUT_DIR / "yearly"
    return (
        yearly_dir / f"county_monthly_{year}.parquet",
        yearly_dir / f"county_seasonal_{year}.parquet",
        yearly_dir / f"bank_exposure_{year}.parquet",
    )


def _combine_years(
    years: range, output_range: tuple[int, int]
) -> tuple[Path, Path, Path]:
    yearly_paths = [_year_paths(year) for year in years]
    frames = [
        pd.concat(
            [pd.read_parquet(paths[index]) for paths in yearly_paths], ignore_index=True
        )
        for index in range(3)
    ]
    suffix = f"{output_range[0]}_{output_range[1]}"
    output_paths = (
        OUTPUT_DIR / f"county_weather_monthly_{suffix}.parquet",
        OUTPUT_DIR / f"county_weather_seasonal_{suffix}.parquet",
        OUTPUT_DIR / f"bank_weather_exposure_{suffix}.parquet",
    )
    for frame, path in zip(frames, output_paths, strict=True):
        _atomic_parquet(frame, path)
    return output_paths


def main() -> None:
    global COUNTY_ZIP_PATH, DEFAULT_NLCD_PATH, OUTPUT_DIR, RAW_DIR, WEIGHTS_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    parser.add_argument("--nlcd-path", type=Path, default=DEFAULT_NLCD_PATH)
    parser.add_argument("--weights-path", type=Path, default=WEIGHTS_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--mock-monthly-path",
        type=Path,
        help="Use prepared county-monthly weather rather than downloading PRISM.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild year outputs even if all three Parquet files already exist.",
    )
    args = parser.parse_args()
    if not START_YEAR <= args.start_year <= args.end_year <= END_YEAR:
        parser.error(f"Year range must be within {START_YEAR}-{END_YEAR}.")
    RAW_DIR = args.raw_dir
    OUTPUT_DIR = args.output_dir
    WEIGHTS_PATH = args.weights_path
    DEFAULT_NLCD_PATH = args.nlcd_path
    COUNTY_ZIP_PATH = RAW_DIR / "tl_2019_us_county.zip"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.mock_monthly_path is not None:
        weights = _load_weights(args.weights_path)
        monthly = pd.read_csv(args.mock_monthly_path, dtype={"fips": "string"})
        required = {
            "fips",
            "year",
            "month",
            "ag_grid_cells",
            "precipitation_mm",
            "gdd_10_30",
            "edd_30_60",
            "tmax_mean_c",
            "tmax_valid_cell_days",
            "temperature_valid_days",
        }
        missing = required - set(monthly.columns)
        if missing:
            raise ValueError(
                f"Mock monthly weather is missing columns: {sorted(missing)}"
            )
        monthly["year"] = pd.to_numeric(monthly["year"], errors="raise").astype(int)
        monthly["month"] = pd.to_numeric(monthly["month"], errors="raise").astype(int)
        monthly["fips"] = _normalize_fips(monthly["fips"])
        if monthly.duplicated(["fips", "year", "month"]).any():
            raise ValueError("Mock monthly weather contains duplicate county-months.")
        expected_years = set(range(args.start_year, args.end_year + 1))
        if set(monthly["year"]) != expected_years:
            raise ValueError(
                "Mock monthly weather years must exactly match the requested "
                f"range {args.start_year}-{args.end_year}."
            )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for year in range(args.start_year, args.end_year + 1):
            year_monthly = monthly.loc[monthly["year"].eq(year)].copy()
            seasonal = _aggregate_county_seasons(year_monthly)
            bank_weather = _aggregate_bank_weather(seasonal, weights, year)
            for frame, path in zip(
                (year_monthly, seasonal, bank_weather),
                _year_paths(year),
                strict=True,
            ):
                _atomic_parquet(frame, path)
        for path in _combine_years(
            range(args.start_year, args.end_year + 1),
            (args.start_year, args.end_year),
        ):
            logging.info("Saved mock weather %s", path)
        return

    if not args.nlcd_path.exists():
        raise FileNotFoundError(
            f"Missing 2016 NLCD land-cover GeoTIFF: {args.nlcd_path}. "
            "Download the NLCD 2016 land-cover product from https://www.mrlc.gov/"
            "national-land-cover-database-nlcd-2016 and pass its path with --nlcd-path."
        )

    weights = _load_weights(args.weights_path)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not COUNTY_ZIP_PATH.exists():
        _download(COUNTY_URL, COUNTY_ZIP_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    years = range(args.start_year, args.end_year + 1)
    lookup: SpatialLookup | None = None
    for year in years:
        year_paths = _year_paths(year)
        if not args.force and all(path.exists() for path in year_paths):
            logging.info("Year %s outputs already exist; skipping", year)
            continue
        logging.info("Processing PRISM weather for %s", year)
        monthly, seasonal, bank_weather, lookup = _process_year(
            year, args.nlcd_path, COUNTY_ZIP_PATH, weights, lookup
        )
        for frame, path in zip(
            (monthly, seasonal, bank_weather), year_paths, strict=True
        ):
            _atomic_parquet(frame, path)
        logging.info(
            "Year %s saved: %s county-months, %s county-seasons, %s bank-seasons",
            year,
            f"{len(monthly):,}",
            f"{len(seasonal):,}",
            f"{len(bank_weather):,}",
        )

    output_paths = _combine_years(years, (args.start_year, args.end_year))
    for path in output_paths:
        logging.info("Saved %s", path)


if __name__ == "__main__":
    main()

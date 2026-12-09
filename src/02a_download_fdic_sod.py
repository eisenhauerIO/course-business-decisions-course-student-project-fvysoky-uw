#!/usr/bin/env python3
"""Download annual branch-level FDIC Summary of Deposits data."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "sod"
API_URL = "https://api.fdic.gov/banks/sod"
START_YEAR = 1994
END_YEAR = 2019
PAGE_SIZE = 10_000
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 60
FIELDS = (
    "CERT",
    "YEAR",
    "BRNUM",
    "UNINUMBR",
    "STALPBR",
    "STCNTYBR",
    "BRSERTYP",
    "DEPSUMBR",
)


def _request_page(year: int, offset: int) -> dict[str, Any]:
    query = urllib.parse.urlencode(
        {
            "filters": f"YEAR:{year}",
            "fields": ",".join(FIELDS),
            "limit": PAGE_SIZE,
            "offset": offset,
        }
    )
    request = urllib.request.Request(
        f"{API_URL}?{query}",
        headers={"User-Agent": "fdic-sod-replication-downloader/1.0"},
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            retry_error: Exception = error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            retry_error = error

        if attempt == MAX_ATTEMPTS:
            raise RuntimeError(
                f"FDIC request failed after {MAX_ATTEMPTS} attempts "
                f"(year={year}, offset={offset})"
            ) from retry_error

        delay = attempt
        logging.warning(
            "FDIC request failed (year=%s offset=%s attempt=%s/%s): %s; "
            "retrying in %s second(s)",
            year,
            offset,
            attempt,
            MAX_ATTEMPTS,
            retry_error,
            delay,
        )
        time.sleep(delay)

    raise RuntimeError("FDIC request retry loop exited unexpectedly")


def _fetch_year(year: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None

    while total is None or offset < total:
        page = _request_page(year, offset)
        try:
            page_total = int(page["meta"]["total"])
            records = page["data"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Unexpected FDIC response format for year {year} at offset {offset}"
            ) from error

        if total is None:
            total = page_total
        elif page_total != total:
            raise ValueError(
                f"FDIC total changed while downloading {year}: {total} to {page_total}"
            )

        if not isinstance(records, list):
            raise ValueError(
                f"FDIC response data is not a list for year {year} at offset {offset}"
            )
        if not records:
            raise ValueError(
                f"FDIC returned an empty page before all {total} rows were fetched "
                f"for {year} (offset {offset})"
            )

        for record in records:
            try:
                rows.append(record["data"])
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"Malformed FDIC record for year {year} at offset {offset}"
                ) from error

        offset += len(records)
        logging.info(
            "Year %s: fetched %s / %s rows",
            year,
            f"{offset:,}",
            f"{total:,}",
        )

    return pd.DataFrame.from_records(rows, columns=FIELDS)


def _download_year(year: int) -> None:
    output_path = OUTPUT_DIR / f"sod_{year}.parquet"
    if output_path.exists():
        existing_fields = set(pq.read_schema(output_path).names)
        missing_fields = set(FIELDS) - existing_fields
        if not missing_fields:
            logging.info("Year %s already exists; skipping %s", year, output_path)
            return
        logging.info(
            "Year %s exists but is missing fields %s; refreshing %s",
            year,
            ", ".join(sorted(missing_fields)),
            output_path,
        )

    frame = _fetch_year(year)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".sod_{year}_",
            suffix=".parquet",
            dir=OUTPUT_DIR,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        frame.to_parquet(temporary_path, index=False)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    logging.info("Year %s: saved %s rows to %s", year, f"{len(frame):,}", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must be less than or equal to --end-year")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for year in range(args.start_year, args.end_year + 1):
        _download_year(year)


if __name__ == "__main__":
    main()

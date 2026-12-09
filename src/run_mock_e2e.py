#!/usr/bin/env python3
"""Run every pipeline stage against tracked mock inputs without touching results/."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MOCK_DIR = PROJECT_ROOT / "data" / "mock"
START_YEAR = 1990
END_YEAR = 2019


def _run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(PROJECT_ROOT / "src" / script), *arguments]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mock-dir", type=Path, default=MOCK_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    archived_results_dir = (PROJECT_ROOT / "results").resolve()
    if output_dir == archived_results_dir or archived_results_dir in output_dir.parents:
        parser.error("--output-dir must not be inside the archived results/ directory.")
    processed_dir = output_dir / "_work" / "processed"
    intermediate_results = processed_dir / "results"
    weather_dir = processed_dir / "prism_weather"

    _run(
        "01_clean_fdic_ris.py",
        "--raw-dir",
        str(args.mock_dir),
        "--output-path",
        str(processed_dir / "fdic_ris_1990_2019.parquet"),
        "--start-year",
        str(START_YEAR),
        "--end-year",
        str(END_YEAR),
    )
    _run(
        "02b_clean_sod_bea.py",
        "--bea-dir",
        str(args.mock_dir / "bea"),
        "--sod-dir",
        str(args.mock_dir / "sod"),
        "--ris-path",
        str(processed_dir / "fdic_ris_1990_2019.parquet"),
        "--output-dir",
        str(processed_dir),
    )
    _run(
        "03_build_prism_weather.py",
        "--start-year",
        str(START_YEAR),
        "--end-year",
        str(END_YEAR),
        "--weights-path",
        str(processed_dir / "bank_county_weights_1990_2019.parquet"),
        "--output-dir",
        str(weather_dir),
        "--mock-monthly-path",
        str(args.mock_dir / "county_weather_monthly.csv.gz"),
    )
    _run(
        "04_baseline_replication.py",
        "--processed-dir",
        str(processed_dir),
        "--results-dir",
        str(intermediate_results),
    )
    _run(
        "05_extended_replication.py",
        "--processed-dir",
        str(processed_dir),
        "--results-dir",
        str(intermediate_results),
        "--figures-dir",
        str(processed_dir / "figures"),
    )
    _run(
        "06_extensions.py",
        "--processed-dir",
        str(processed_dir),
        "--processed-results-dir",
        str(intermediate_results),
        "--results-dir",
        str(output_dir),
    )


if __name__ == "__main__":
    main()

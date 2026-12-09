[![Run Notebook](https://github.com/eisenhauerIO/course-business-decisions-course-student-project-fvysoky-uw/actions/workflows/run-notebook.yml/badge.svg)](https://github.com/eisenhauerIO/course-business-decisions-course-student-project-fvysoky-uw/actions/workflows/run-notebook.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# Heat Shocks and Agricultural Loan Repayment

This ECON 481 (Data Science Computing for Economics) student project replicates and extends
Jaromczyk, Ifft, and Ortiz-Bobea (2026), “Heat Shocks and Agricultural Loan
Repayment.” The analysis studies whether extreme heat affects agricultural
loan delinquency at U.S. banks, using annual FDIC bank reports, bank branch
locations, county agricultural output, and PRISM weather.

The research pipeline creates its inputs under `data/raw/` and
`data/processed/`. The tracked CSVs in [`results/`](results/) are the
publication-ready outputs used by [`project.ipynb`](project.ipynb). The
notebook reads only those CSVs, so it can run in CI without downloading or
rebuilding the underlying datasets.

## Pipeline

Run the numbered scripts in order when the required source data are available:

1. `src/01_clean_fdic_ris.py` — clean FDIC Report of Income and Condition
   (RIS) bank-year data and construct loan delinquency outcomes.
2. `src/02a_download_fdic_sod.py` — download annual FDIC Summary of Deposits
   branch records, including branch service type (`BRSERTYP`).
3. `src/02b_clean_sod_bea.py` — retain eligible office types (11, 12, and 24),
   merge county agricultural GDP from BEA CAGDP2, and calculate branch-share,
   agricultural-GDP, and combined bank-county exposure weights.
4. `src/03_build_prism_weather.py` — process daily PRISM temperature and
   precipitation, calculate degree days using double-sine temperature
   interpolation, apply the NLCD agricultural land mask, and aggregate county
   and bank weather.
5. `src/04_baseline_replication.py` — construct the estimation panel and
   replicate Table 1 and the six baseline Table 2 specifications.
6. `src/05_extended_replication.py` — estimate regional-season, maximum
   temperature, geographic concentration, and weather-dynamics results.
7. `src/06_extensions.py` — estimate robustness checks for time controls,
   exposure weights, and delinquency outcomes, then export tidy CSV results
   to `results/`.

The upstream stages require the source data and configured geospatial
dependencies listed in [`environment.yml`](environment.yml). They are not
run by the notebook workflow.

## Reproduce the results

Notebook execution uses the archived empirical CSVs in `results/` by default.
Run `python src/run_mock_e2e.py --output-dir /tmp/heat-shocks-mock` to execute
the full pipeline using the small tracked synthetic inputs in `data/mock/`.
Mock data validates end-to-end code execution; it does not reproduce the
empirical findings.

## Reproduce the notebook

Create the project environment with Micromamba from `environment.yml`, then
run:

```bash
pytest --nbmake project.ipynb
```

The notebook loads its tables from `results/*.csv` and creates comparison
tables and figures in the notebook output. It does not read from
`data/raw/` or `data/processed/`.

Run the project checks with:

```bash
ruff check .
ruff format --check .
pytest
```

## Replication scope

The replication closely matches the paper’s bank-level mean maximum
temperature and precipitation, and the main delayed growing-degree-day
estimates are similar to the published results. Remaining differences
include GDD/EDD summary statistics, loan-volume levels, and estimation
sample counts. The notebook reports these discrepancies alongside the
published estimates rather than presenting them as exact matches.

The available local files do not contain the county-year temperature-bin
kernels needed for the paper’s shifted-bin marginal responses, or the
randomized-year draws needed to reproduce its permutation bands. County-level
ERS-region inputs for the corresponding regional figure are also not present.
The notebook marks these items as out of scope and shows the available
coefficient-dynamics and bank-level agricultural-specialization results
instead.

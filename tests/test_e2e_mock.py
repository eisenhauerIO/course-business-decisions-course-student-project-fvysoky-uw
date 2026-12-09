"""Fast end-to-end test for the tracked synthetic pipeline inputs."""

import subprocess
import sys
import time
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CSVS = {
    "extended_replication_scope.csv",
    "extension_a_time_controls.csv",
    "extension_b_exposure_weights.csv",
    "extension_c_delinquency_margins.csv",
    "figure2_lead_lag_coefficients.csv",
    "figure5_specialization_coefficients.csv",
    "season_window_sensitivity.csv",
    "table1_summary.csv",
    "table2_replication.csv",
    "table3_regional_seasons.csv",
    "table4_tmax_regional_seasons.csv",
    "table5_geographic_concentration.csv",
    "tmax_season_sensitivity.csv",
}
ESTIMATE_CSVS = EXPECTED_CSVS - {
    "extended_replication_scope.csv",
    "table1_summary.csv",
}
REQUIRED_COLUMNS = {
    "extended_replication_scope.csv": {"panel", "status", "missing_input"},
    "extension_a_time_controls.csv": {"term", "estimate", "std_error", "model", "n"},
    "extension_b_exposure_weights.csv": {
        "term",
        "estimate",
        "std_error",
        "weighting",
        "n",
    },
    "extension_c_delinquency_margins.csv": {
        "term",
        "estimate",
        "std_error",
        "outcome_label",
        "n",
    },
    "figure2_lead_lag_coefficients.csv": {
        "term",
        "estimate",
        "std_error",
        "period",
        "n",
    },
    "figure5_specialization_coefficients.csv": {
        "term",
        "estimate",
        "std_error",
        "specialization_tercile",
    },
    "season_window_sensitivity.csv": {"term", "estimate", "std_error", "season"},
    "table1_summary.csv": {
        "variable",
        "label",
        "replication_n",
        "replication_mean",
        "replication_sd",
    },
    "table2_replication.csv": {"term", "estimate", "std_error", "model", "n"},
    "table3_regional_seasons.csv": {
        "term",
        "estimate",
        "std_error",
        "season_assignment",
    },
    "table4_tmax_regional_seasons.csv": {
        "term",
        "estimate",
        "std_error",
        "season_assignment",
    },
    "table5_geographic_concentration.csv": {
        "term",
        "estimate",
        "std_error",
        "group",
    },
    "tmax_season_sensitivity.csv": {"term", "estimate", "std_error", "season"},
}


def test_mock_pipeline_and_notebook_execute(tmp_path, monkeypatch):
    results_dir = tmp_path / "mock-results"
    started = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "run_mock_e2e.py"),
            "--output-dir",
            str(results_dir),
        ],
        cwd=ROOT,
        check=True,
        timeout=15,
    )

    csv_paths = {path.name: path for path in results_dir.glob("*.csv")}
    assert set(csv_paths) == EXPECTED_CSVS
    for filename, path in csv_paths.items():
        frame = pd.read_csv(path)
        assert not frame.empty, filename
        assert frame.columns.is_unique, filename
        assert REQUIRED_COLUMNS[filename].issubset(frame.columns), filename
        for column in frame.select_dtypes(include="number"):
            values = frame[column].dropna().to_numpy(dtype=float)
            assert np.isfinite(values).all(), f"{filename}: {column}"
    for filename in ESTIMATE_CSVS:
        estimates = pd.read_csv(csv_paths[filename])
        assert {"estimate", "std_error"}.issubset(estimates.columns), filename
        assert np.isfinite(estimates[["estimate", "std_error"]].to_numpy()).all(), (
            filename
        )

    monkeypatch.setenv("RESULTS_DIR", str(results_dir))
    notebook = nbformat.read(ROOT / "project.ipynb", as_version=4)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    assert time.perf_counter() - started < 15

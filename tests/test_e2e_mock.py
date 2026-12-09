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
    "extension_d_placebo_lead_test.csv",
    "extension_d_precision_bounds.csv",
    "extension_d_validity_and_mechanisms.csv",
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
    "extension_d_placebo_lead_test.csv",
    "extension_d_precision_bounds.csv",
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
    "extension_d_validity_and_mechanisms.csv": {
        "check",
        "period",
        "term",
        "estimate",
        "std_error",
        "p_value",
        "outcome_units",
        "n",
    },
    "extension_d_placebo_lead_test.csv": {
        "test",
        "null_hypothesis",
        "statistic_type",
        "statistic",
        "degrees_of_freedom",
        "p_value",
        "n",
        "tested_terms",
    },
    "extension_d_precision_bounds.csv": {
        "source",
        "term",
        "estimate_bp_per_degree_day",
        "upper_95_ci_bp_per_degree_day",
        "mde_80_power_bp_per_degree_day",
        "weather_sd_degree_days",
        "estimate_bp_per_1sd",
        "upper_95_ci_bp_per_1sd",
        "mde_80_power_bp_per_1sd",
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
    validity = pd.read_csv(csv_paths["extension_d_validity_and_mechanisms.csv"])
    assert {
        "Observed analysis-panel exit",
        "Pre/post-2000 ARPA period split",
        "Post-minus-pre interaction",
    }.issubset(set(validity["check"]))

    monkeypatch.setenv("RESULTS_DIR", str(results_dir))
    validity = pd.read_csv(csv_paths["extension_d_validity_and_mechanisms.csv"])
    assert validity.notna().all().all()
    precision = pd.read_csv(csv_paths["extension_d_precision_bounds.csv"])
    assert precision.notna().all().all()
    assert np.isfinite(precision.select_dtypes(include="number").to_numpy()).all()
    np.testing.assert_allclose(
        precision["mde_80_power_bp_per_degree_day"],
        2.8 * precision["std_error_bp_per_degree_day"],
    )
    np.testing.assert_allclose(
        precision["upper_95_ci_bp_per_degree_day"],
        precision["estimate_bp_per_degree_day"]
        + 1.96 * precision["std_error_bp_per_degree_day"],
    )
    np.testing.assert_allclose(
        precision["mde_80_power_bp_per_1sd"],
        2.8
        * precision["std_error_bp_per_degree_day"]
        * precision["weather_sd_degree_days"],
    )
    placebo = pd.read_csv(csv_paths["extension_d_placebo_lead_test.csv"])
    assert placebo.notna().all().all()
    assert np.isfinite(placebo.select_dtypes(include="number").to_numpy()).all()
    assert placebo.loc[0, "degrees_of_freedom"] == 4

    notebook = nbformat.read(ROOT / "project.ipynb", as_version=4)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    assert time.perf_counter() - started < 15

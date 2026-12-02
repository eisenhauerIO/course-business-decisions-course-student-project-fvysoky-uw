"""Focused tests for SOD field refresh, branch filtering, and exposure weights."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relative_path: str):
    module_path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sod_downloader = _load_module("sod_downloader", "src/02a_download_fdic_sod.py")
sod_cleaner = _load_module("sod_cleaner", "src/02b_clean_sod_bea.py")


def test_downloader_refreshes_old_parquet_schema(tmp_path, monkeypatch):
    output_path = tmp_path / "sod_2019.parquet"
    old_fields = [field for field in sod_downloader.FIELDS if field != "BRSERTYP"]
    pd.DataFrame([{field: 1 for field in old_fields}]).to_parquet(output_path)
    monkeypatch.setattr(sod_downloader, "OUTPUT_DIR", tmp_path)

    downloaded = pd.DataFrame([{field: 1 for field in sod_downloader.FIELDS}])
    fetched = []

    def fetch_year(year):
        fetched.append(year)
        return downloaded

    monkeypatch.setattr(sod_downloader, "_fetch_year", fetch_year)
    sod_downloader._download_year(2019)

    assert fetched == [2019]
    assert "BRSERTYP" in pd.read_parquet(output_path).columns


def test_clean_sod_filters_to_paper_branch_types(tmp_path):
    path = tmp_path / "sod_2019.parquet"
    pd.DataFrame(
        {
            "CERT": ["100", "100", "100", "100", "100"],
            "YEAR": [2019] * 5,
            "BRNUM": ["1", "2", "3", "4", "5"],
            "UNINUMBR": ["1", "2", "3", "4", "5"],
            "STALPBR": ["AL"] * 5,
            "STCNTYBR": ["1001"] * 5,
            "BRSERTYP": [11, 12, 24, 13, 23],
            "DEPSUMBR": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    ).to_parquet(path)

    annual = sod_cleaner._clean_sod_year(path, 2019)

    assert len(annual) == 1
    assert annual.iloc[0]["branch_count"] == 3
    assert annual.iloc[0]["branch_deposits"] == 60.0


def test_combined_exposure_weight_normalizes_branch_share_times_gdp():
    annual = pd.DataFrame(
        {
            "CERT": ["100", "100"],
            "year": [2019, 2019],
            "fips": ["01001", "01003"],
            "branch_count": [3, 1],
            "branch_deposits": [100.0, 200.0],
        }
    )
    county_gdp = pd.DataFrame(
        {
            "fips": ["01001", "01003"],
            "ag_gdp_mean_2001_2019": [20.0, 80.0],
            "ag_gdp_years": [19, 19],
        }
    )

    weights = sod_cleaner._build_weights(annual, county_gdp).set_index("fips")

    assert weights.loc["01001", "p_ict"] == 0.75
    assert weights.loc["01001", "g_ict"] == 0.2
    assert abs(weights.loc["01001", "w_ict"] - 3 / 7) < 1e-12
    assert abs(weights.loc["01003", "w_ict"] - 4 / 7) < 1e-12

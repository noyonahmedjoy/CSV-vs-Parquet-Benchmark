from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csv_parquet_benchmark.config import BenchmarkConfig, load_config


@pytest.fixture(scope="session")
def config() -> BenchmarkConfig:
    return load_config()


@pytest.fixture(scope="session")
def raw_available(config: BenchmarkConfig) -> bool:
    return any(config.raw_path(name).exists() for name in config.datasets)


@pytest.fixture(scope="session")
def prepared_available(config: BenchmarkConfig) -> bool:
    return all(
        config.data_path(name, file_format).exists() for name in config.datasets for file_format in config.formats
    )


@pytest.fixture
def require_raw(raw_available: bool) -> None:
    if not raw_available:
        pytest.skip("Raw datasets are not present; run scripts/download_datasets.py")


@pytest.fixture
def require_prepared(prepared_available: bool) -> None:
    if not prepared_available:
        pytest.skip("Prepared datasets are not present; run scripts/prepare_datasets.py")


@pytest.fixture
def isolated_config(config: BenchmarkConfig, tmp_path: Path) -> BenchmarkConfig:
    raw = copy.deepcopy(config.raw)
    return BenchmarkConfig(raw=raw, root=tmp_path)


@pytest.fixture
def mixed_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = 200
    return pd.DataFrame(
        {
            "integer": rng.integers(0, 100, rows).astype("int64"),
            "real": rng.normal(size=rows) / 3.0,
            "category": pd.Series(rng.choice(["a", "b", "c, d", '"e"'], rows), dtype="str").where(
                rng.random(rows) > 0.1
            ),
            "label": pd.Series(rng.choice(["yes", "no"], rows), dtype="str"),
        }
    )

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from csv_parquet_benchmark.config import BenchmarkConfig
from csv_parquet_benchmark.conversion import read_format
from csv_parquet_benchmark.splits import load_split, make_split, split_digest


def test_split_is_reproducible_for_fixed_seed(config: BenchmarkConfig) -> None:
    spec = config.datasets["adult"]
    target = pd.Series(np.repeat(["a", "b"], [800, 200]))
    first = make_split(spec, target, 0.2, 42)
    second = make_split(spec, target, 0.2, 42)
    other = make_split(spec, target, 0.2, 7)
    assert split_digest(*first) == split_digest(*second)
    assert split_digest(*first) != split_digest(*other)


def test_classification_split_is_stratified(config: BenchmarkConfig) -> None:
    spec = config.datasets["adult"]
    target = pd.Series(np.repeat(["a", "b"], [800, 200]))
    train, test = make_split(spec, target, 0.2, 42)
    assert len(test) == 200
    assert (target.iloc[test] == "b").sum() == 40
    assert np.intersect1d(train, test).size == 0
    assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(1000))


def test_regression_split_is_random_partition(config: BenchmarkConfig) -> None:
    spec = config.datasets["california_housing"]
    target = pd.Series(np.linspace(0.0, 1.0, 500))
    train, test = make_split(spec, target, 0.2, 42)
    assert len(test) == 100
    assert not np.array_equal(test, np.arange(400, 500))


@pytest.mark.usefixtures("require_prepared")
@pytest.mark.parametrize("dataset", ["adult", "covertype", "california_housing", "bike_sharing"])
def test_stored_split_matches_regenerated_split(config: BenchmarkConfig, dataset: str) -> None:
    manifest_path = config.path("metadata_dir") / "splits.json"
    if not manifest_path.exists() or not config.split_path(dataset).exists():
        pytest.skip("Splits not generated; run scripts/generate_splits.py")
    spec = config.datasets[dataset]
    train, test = load_split(config, dataset)
    assert split_digest(train, test) == json.loads(manifest_path.read_text(encoding="utf-8"))[dataset]["sha256"]
    for file_format in config.formats:
        target = read_format(config, config.data_path(dataset, file_format), file_format)[spec.target]
        regenerated = make_split(spec, target, float(config.experiment["test_size"]), config.seed)
        assert split_digest(*regenerated) == split_digest(train, test)
    assert abs(len(test) / (len(train) + len(test)) - 0.2) < 1e-3

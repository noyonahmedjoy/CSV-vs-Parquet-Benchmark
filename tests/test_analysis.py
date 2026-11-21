from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csv_parquet_benchmark.analysis import (
    AnalysisError,
    holm_adjust,
    load_runs,
    paired_tests,
    predictive_equivalence,
    rank_biserial,
)
from csv_parquet_benchmark.config import BenchmarkConfig


def synthetic_runs(parquet_shift: float) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for repetition in range(1, 11):
        for file_format in ("csv", "parquet"):
            base = 1.0 + rng.normal(0, 0.01)
            shift = parquet_shift if file_format == "parquet" else 0.0
            rows.append(
                {
                    "dataset": "adult",
                    "model_family": "linear",
                    "file_format": file_format,
                    "repetition": repetition,
                    "load_time_s": base + shift,
                    "preprocess_time_s": base,
                    "train_time_s": base,
                    "predict_time_s": base,
                    "total_time_s": 3 * base + shift,
                    "peak_rss_mb": 100.0 + rng.normal(0, 1),
                    "accuracy": 0.85,
                    "f1_macro": 0.78,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "r2": np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_missing_results_raise_clear_error(tmp_path: Path) -> None:
    with pytest.raises(AnalysisError, match="No benchmark results"):
        load_runs(tmp_path / "benchmark_runs.jsonl")


def test_warmups_and_failures_are_excluded(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    records = pd.DataFrame(
        [
            {"run_id": "a", "phase": "warmup", "status": "success"},
            {"run_id": "b", "phase": "measured", "status": "failed"},
            {"run_id": "b", "phase": "measured", "status": "success"},
        ]
    )
    records.to_json(path, orient="records", lines=True)
    runs, counts = load_runs(path)
    assert list(runs["run_id"]) == ["b"]
    assert counts["failed_records"] == 1 and counts["warmup_records"] == 1


def test_holm_adjustment() -> None:
    adjusted = holm_adjust(np.array([0.01, 0.04, 0.03, np.nan]))
    assert np.allclose(adjusted[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])


def test_rank_biserial_extremes() -> None:
    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([-1.0, -2.0])) == -1.0
    assert rank_biserial(np.zeros(4)) == 0.0


def test_paired_tests_detect_consistent_shift(config: BenchmarkConfig) -> None:
    table = paired_tests(synthetic_runs(parquet_shift=-0.5), config)
    primary = table[table["family"] == "primary"].iloc[0]
    assert primary["n_pairs"] == 10
    assert primary["p_value"] == pytest.approx(0.001953125)
    assert primary["rank_biserial"] == -1.0
    assert primary["median_pct_difference"] < 0


def test_identical_predictions_are_equivalent(config: BenchmarkConfig) -> None:
    table = predictive_equivalence(synthetic_runs(parquet_shift=0.0), config)
    assert table["equivalent_within_margin"].all()
    assert (table["max_abs_difference"] == 0).all()

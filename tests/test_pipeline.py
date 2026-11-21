from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from csv_parquet_benchmark.benchmark import RunTask, build_plan, execute_run
from csv_parquet_benchmark.config import BenchmarkConfig, ConfigError, validate_locked_config
from csv_parquet_benchmark.datasets import feature_columns, split_features
from csv_parquet_benchmark.models import build_pipeline


@pytest.mark.parametrize("dataset", ["adult", "covertype", "california_housing", "bike_sharing"])
def test_target_is_excluded_from_features(config: BenchmarkConfig, dataset: str) -> None:
    spec = config.datasets[dataset]
    columns = [spec.target, "feature_a", "feature_b", *spec.categorical_features]
    numerical, categorical = split_features(spec, columns)
    assert spec.target not in numerical + categorical
    assert {"feature_a", "feature_b"} <= set(numerical)


def test_bike_sharing_leakage_columns_never_used(config: BenchmarkConfig) -> None:
    spec = config.datasets["bike_sharing"]
    columns = ["dteday", "season", "hr", "temp", "casual", "registered", "cnt"]
    features = feature_columns(spec, columns)
    assert not {"casual", "registered", "cnt", "dteday"} & set(features)
    pipeline = build_pipeline(config, spec, "random_forest", columns)
    used = {column for _, _, selected in pipeline.named_steps["preprocess"].transformers for column in selected}
    assert not {"casual", "registered", "cnt", "dteday"} & used


def test_config_without_leakage_exclusion_is_rejected(config: BenchmarkConfig) -> None:
    raw = copy.deepcopy(config.raw)
    raw["datasets"]["bike_sharing"]["excluded_features"] = ["dteday"]
    with pytest.raises(ConfigError):
        validate_locked_config(BenchmarkConfig(raw=raw, root=config.root))


def test_preprocessing_is_fit_on_training_rows_only(config: BenchmarkConfig) -> None:
    spec = config.datasets["california_housing"]
    train = pd.DataFrame({"x": [1.0, 2.0, np.nan, 3.0], "MedHouseVal": [1.0, 2.0, 3.0, 4.0]})
    test = pd.DataFrame({"x": [np.nan, 1000.0], "MedHouseVal": [0.0, 0.0]})
    pipeline = build_pipeline(config, spec, "linear", list(train.columns))
    preprocessor = pipeline.named_steps["preprocess"]
    preprocessor.fit(train.drop(columns="MedHouseVal"))
    imputer = preprocessor.named_transformers_["numerical"].named_steps["impute"]
    scaler = preprocessor.named_transformers_["numerical"].named_steps["scale"]
    assert imputer.statistics_[0] == 2.0
    assert scaler.mean_[0] == pytest.approx(2.0)
    transformed = preprocessor.transform(test.drop(columns="MedHouseVal"))
    assert transformed.shape == (2, 1)


def test_random_forest_pipeline_does_not_scale(config: BenchmarkConfig) -> None:
    spec = config.datasets["california_housing"]
    pipeline = build_pipeline(config, spec, "random_forest", ["x", "MedHouseVal"])
    numerical = pipeline.named_steps["preprocess"].transformers[0][1]
    assert "scale" not in numerical.named_steps


def test_locked_model_settings(config: BenchmarkConfig) -> None:
    classifier = build_pipeline(config, config.datasets["adult"], "linear", ["age", "income"]).named_steps["model"]
    forest = build_pipeline(config, config.datasets["covertype"], "random_forest", ["a", "Cover_Type"]).named_steps["model"]
    regressor = build_pipeline(config, config.datasets["bike_sharing"], "linear", ["temp", "cnt"]).named_steps["model"]
    assert (classifier.C, classifier.max_iter, classifier.random_state) == (1.0, 1000, 42)
    assert (forest.n_estimators, forest.random_state, forest.n_jobs) == (100, 42, 1)
    assert regressor.n_jobs == 1


def test_plan_pairs_formats_and_is_deterministic(config: BenchmarkConfig) -> None:
    first = build_plan(config, ["adult"], repetitions=10, warmups=1, session_id="s1")
    second = build_plan(config, ["adult"], repetitions=10, warmups=1, session_id="s2")
    measured = [task for task in first if task.phase == "measured"]
    assert len(measured) == 2 * 2 * 10
    assert len({task.run_id for task in measured}) == len(measured)
    assert [t.run_id for t in first if t.phase == "measured"] == [t.run_id for t in second if t.phase == "measured"]
    orders = {(t.model_family, t.repetition): [] for t in measured}
    for task in measured:
        orders[(task.model_family, task.repetition)].append(task.file_format)
    assert all(sorted(order) == ["csv", "parquet"] for order in orders.values())
    assert len({tuple(order) for order in orders.values()}) == 2


@pytest.mark.usefixtures("require_prepared")
def test_single_run_produces_identical_predictions_for_both_formats(config: BenchmarkConfig) -> None:
    if not config.split_path("bike_sharing").exists():
        pytest.skip("Splits not generated; run scripts/generate_splits.py")
    results = {}
    for file_format in config.formats:
        task = RunTask("test", "test", "test", "bike_sharing", "linear", file_format, "measured", 1, 1)
        results[file_format] = execute_run(task)
    csv, parquet = results["csv"], results["parquet"]
    assert csv["prediction_sha256"] == parquet["prediction_sha256"]
    assert csv["rmse"] == parquet["rmse"]
    assert csv["input_features"] == parquet["input_features"] == 12
    assert csv["total_time_s"] == pytest.approx(csv["load_time_s"] + csv["preprocess_time_s"] + csv["train_time_s"])

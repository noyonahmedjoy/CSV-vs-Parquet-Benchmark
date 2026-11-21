from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from csv_parquet_benchmark.config import BenchmarkConfig, DatasetSpec
from csv_parquet_benchmark.datasets import split_features
from csv_parquet_benchmark.preprocessing import build_preprocessor

ESTIMATORS: dict[str, type[BaseEstimator]] = {
    "LogisticRegression": LogisticRegression,
    "LinearRegression": LinearRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "RandomForestRegressor": RandomForestRegressor,
}

SCALED_FAMILIES = {"linear"}


def build_estimator(config: BenchmarkConfig, family: str, task: str) -> BaseEstimator:
    name, params = config.model_spec(family, task)
    return ESTIMATORS[name](**params)


def build_pipeline(config: BenchmarkConfig, spec: DatasetSpec, family: str, columns: list[str]) -> Pipeline:
    numerical, categorical = split_features(spec, columns)
    preprocessor = build_preprocessor(numerical, categorical, scale_numerical=family in SCALED_FAMILIES)
    return Pipeline([("preprocess", preprocessor), ("model", build_estimator(config, family, spec.task))])

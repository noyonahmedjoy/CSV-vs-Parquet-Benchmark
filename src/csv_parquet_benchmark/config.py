from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "benchmark.yaml"

LOCKED_EXPERIMENT = {
    "random_seed": 42,
    "test_size": 0.2,
    "warmup_runs": 1,
    "measured_runs": 10,
    "cpu_threads": 1,
    "timing_mode": "warm-cache",
    "formats": ["csv", "parquet"],
    "model_families": ["linear", "random_forest"],
}

LOCKED_PARQUET = {"engine": "pyarrow", "compression": "snappy"}

LOCKED_MODELS = {
    "linear": {
        "classification": ("LogisticRegression", {"C": 1.0, "max_iter": 1000, "random_state": 42}),
        "regression": ("LinearRegression", {"n_jobs": 1}),
    },
    "random_forest": {
        "classification": ("RandomForestClassifier", {"n_estimators": 100, "random_state": 42, "n_jobs": 1}),
        "regression": ("RandomForestRegressor", {"n_estimators": 100, "random_state": 42, "n_jobs": 1}),
    },
}

LOCKED_DATASETS = {
    "adult": ("classification", "income", 48842, 15),
    "covertype": ("classification", "Cover_Type", 581012, 55),
    "california_housing": ("regression", "MedHouseVal", 20640, 9),
    "bike_sharing": ("regression", "cnt", 17379, 14),
}

LEAKAGE_COLUMNS = {"bike_sharing": {"casual", "registered"}}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    raw_file: str
    source: str
    task: str
    target: str
    expected_rows: int
    expected_columns: int
    categorical_features: tuple[str, ...]
    excluded_features: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkConfig:
    raw: dict[str, Any]
    root: Path

    def path(self, key: str) -> Path:
        return self.root / self.raw["paths"][key]

    @property
    def experiment(self) -> dict[str, Any]:
        return self.raw["experiment"]

    @property
    def analysis(self) -> dict[str, Any]:
        return self.raw["analysis"]

    @property
    def seed(self) -> int:
        return int(self.experiment["random_seed"])

    @property
    def formats(self) -> list[str]:
        return list(self.experiment["formats"])

    @property
    def model_families(self) -> list[str]:
        return list(self.experiment["model_families"])

    @property
    def csv_options(self) -> dict[str, Any]:
        return self.raw["storage"]["csv"]

    @property
    def parquet_options(self) -> dict[str, Any]:
        return self.raw["storage"]["parquet"]

    @property
    def datasets(self) -> dict[str, DatasetSpec]:
        return {
            name: DatasetSpec(
                name=name,
                raw_file=spec["raw_file"],
                source=spec["source"],
                task=spec["task"],
                target=spec["target"],
                expected_rows=int(spec["expected_rows"]),
                expected_columns=int(spec["expected_columns"]),
                categorical_features=tuple(spec["categorical_features"]),
                excluded_features=tuple(spec["excluded_features"]),
            )
            for name, spec in self.raw["datasets"].items()
        }

    def model_spec(self, family: str, task: str) -> tuple[str, dict[str, Any]]:
        spec = self.raw["models"][family][task]
        return spec["estimator"], dict(spec["params"])

    def raw_path(self, dataset: str) -> Path:
        return self.path("raw_dir") / self.datasets[dataset].raw_file

    def data_path(self, dataset: str, file_format: str) -> Path:
        return self.path(f"{file_format}_dir") / f"{dataset}.{file_format}"

    def split_path(self, dataset: str) -> Path:
        return self.path("splits_dir") / f"{dataset}_split.npz"

    def fingerprint(self) -> str:
        payload = json.dumps(
            {key: self.raw[key] for key in ("experiment", "storage", "models", "datasets")},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> BenchmarkConfig:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = BenchmarkConfig(raw=raw, root=PROJECT_ROOT)
    validate_locked_config(config)
    return config


def validate_locked_config(config: BenchmarkConfig) -> None:
    problems: list[str] = []
    for key, expected in LOCKED_EXPERIMENT.items():
        actual = config.experiment.get(key)
        if actual != expected:
            problems.append(f"experiment.{key}: expected {expected!r}, found {actual!r}")
    for key, expected in LOCKED_PARQUET.items():
        actual = config.parquet_options.get(key)
        if actual != expected:
            problems.append(f"storage.parquet.{key}: expected {expected!r}, found {actual!r}")
    for family, tasks in LOCKED_MODELS.items():
        for task, (estimator, params) in tasks.items():
            try:
                actual = config.model_spec(family, task)
            except KeyError:
                problems.append(f"models.{family}.{task}: missing")
                continue
            if actual != (estimator, params):
                problems.append(f"models.{family}.{task}: expected {(estimator, params)!r}, found {actual!r}")
    datasets = config.datasets
    if set(datasets) != set(LOCKED_DATASETS):
        problems.append(f"datasets: expected {sorted(LOCKED_DATASETS)}, found {sorted(datasets)}")
    for name, (task, target, rows, columns) in LOCKED_DATASETS.items():
        spec = datasets.get(name)
        if spec is None:
            continue
        if (spec.task, spec.target, spec.expected_rows, spec.expected_columns) != (task, target, rows, columns):
            problems.append(f"datasets.{name}: task/target/shape differ from the locked protocol")
        if spec.target in spec.excluded_features or spec.target in spec.categorical_features:
            problems.append(f"datasets.{name}: target listed as a feature setting")
        missing_leakage = LEAKAGE_COLUMNS.get(name, set()) - set(spec.excluded_features)
        if missing_leakage:
            problems.append(f"datasets.{name}: leakage columns not excluded: {sorted(missing_leakage)}")
    if problems:
        raise ConfigError("Locked research configuration violated:\n  " + "\n  ".join(problems))

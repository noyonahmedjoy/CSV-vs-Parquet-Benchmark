from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from csv_parquet_benchmark.config import BenchmarkConfig
from csv_parquet_benchmark.conversion import sha256_file


class ValidationError(AssertionError):
    pass


def logical_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        return "string"
    return f"unsupported:{series.dtype}"


def logical_schema(frame: pd.DataFrame) -> list[tuple[str, str]]:
    return [(column, logical_type(frame[column])) for column in frame.columns]


def normalize_logical(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = {}
    for column, kind in logical_schema(frame):
        series = frame[column]
        if kind == "integer":
            normalized[column] = series.astype("int64")
        elif kind == "float":
            normalized[column] = series.astype("float64")
        elif kind == "string":
            normalized[column] = series.astype("str")
        else:
            normalized[column] = series
    return pd.DataFrame(normalized, index=pd.RangeIndex(len(frame)))


def profile(frame: pd.DataFrame, target: str) -> dict[str, Any]:
    target_series = frame[target]
    if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() > 50:
        target_summary = {
            "mean": float(target_series.mean()),
            "std": float(target_series.std()),
            "min": float(target_series.min()),
            "median": float(target_series.median()),
            "max": float(target_series.max()),
        }
    else:
        target_summary = {str(k): int(v) for k, v in target_series.value_counts().sort_index().items()}
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "column_names": list(frame.columns),
        "logical_schema": {column: kind for column, kind in logical_schema(frame)},
        "missing_by_column": {c: int(v) for c, v in frame.isna().sum().items() if v},
        "missing_total": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_distribution": target_summary,
    }


def compare_frames(expected: pd.DataFrame, actual: pd.DataFrame, label: str) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    checks["row_count"] = len(expected) == len(actual)
    checks["column_count"] = expected.shape[1] == actual.shape[1]
    checks["column_names_and_order"] = list(expected.columns) == list(actual.columns)
    checks["logical_schema"] = logical_schema(expected) == logical_schema(actual)
    if not all(checks.values()):
        raise ValidationError(f"{label}: structural mismatch {checks}")
    left = normalize_logical(expected)
    right = normalize_logical(actual)
    checks["missing_counts"] = left.isna().sum().equals(right.isna().sum())
    checks["missing_positions"] = bool((left.isna().to_numpy() == right.isna().to_numpy()).all())
    checks["duplicate_count"] = int(left.duplicated().sum()) == int(right.duplicated().sum())
    numeric_columns = [c for c, kind in logical_schema(left) if kind in ("integer", "float")]
    string_columns = [c for c, kind in logical_schema(left) if kind == "string"]
    checks["numerical_values_exact"] = all(
        np.array_equal(left[c].to_numpy(), right[c].to_numpy(), equal_nan=True) for c in numeric_columns
    )
    checks["categorical_values_exact"] = all(left[c].equals(right[c]) for c in string_columns)
    try:
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        checks["frame_equal"] = True
    except AssertionError:
        checks["frame_equal"] = False
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValidationError(f"{label}: failed checks {failed}")
    return checks


def compare_targets(expected: pd.Series, actual: pd.Series, label: str) -> None:
    if not normalize_logical(expected.to_frame())[expected.name].equals(normalize_logical(actual.to_frame())[actual.name]):
        raise ValidationError(f"{label}: target values differ")


def raw_checksum_path(config: BenchmarkConfig) -> Path:
    return config.path("metadata_dir") / "raw_checksums.json"


def compute_raw_checksums(config: BenchmarkConfig) -> dict[str, dict[str, Any]]:
    checksums = {}
    for name, spec in config.datasets.items():
        path = config.raw_path(name)
        if not path.exists():
            raise ValidationError(f"Raw dataset missing: {path}")
        checksums[spec.raw_file] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return checksums


def verify_raw_checksums(config: BenchmarkConfig, create_if_missing: bool = False) -> dict[str, dict[str, Any]]:
    manifest = raw_checksum_path(config)
    current = compute_raw_checksums(config)
    if not manifest.exists():
        if not create_if_missing:
            raise ValidationError(f"Raw checksum manifest missing: {manifest}. Run scripts/prepare_datasets.py first.")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(current, indent=2), encoding="utf-8")
        return current
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    changed = [name for name, entry in recorded.items() if current.get(name) != entry]
    if changed:
        raise ValidationError(f"Raw datasets changed since checksums were recorded: {changed}")
    return current

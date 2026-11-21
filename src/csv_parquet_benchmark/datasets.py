from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from csv_parquet_benchmark.config import BenchmarkConfig, DatasetSpec

ADULT_MISSING_TOKENS = ("?", "")
ADULT_INCOME_LABELS = {"<=50K": "<=50K", "<=50K.": "<=50K", ">50K": ">50K", ">50K.": ">50K"}


class DatasetError(ValueError):
    pass


def read_raw(config: BenchmarkConfig, spec: DatasetSpec, **read_options: Any) -> pd.DataFrame:
    path = config.raw_path(spec.name)
    if not path.exists():
        raise DatasetError(f"Raw dataset missing: {path}")
    frame = pd.read_csv(path, **read_options)
    check_raw_shape(spec, frame)
    return frame


def check_raw_shape(spec: DatasetSpec, frame: pd.DataFrame) -> None:
    if spec.target not in frame.columns:
        raise DatasetError(f"{spec.name}: target column '{spec.target}' not found")
    if frame.shape != (spec.expected_rows, spec.expected_columns):
        raise DatasetError(
            f"{spec.name}: expected shape {(spec.expected_rows, spec.expected_columns)}, found {frame.shape}"
        )
    unknown = set(spec.categorical_features) - set(frame.columns)
    if unknown:
        raise DatasetError(f"{spec.name}: categorical features not found: {sorted(unknown)}")


def clean_adult(config: BenchmarkConfig, spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = read_raw(config, spec, dtype=str, keep_default_na=False)
    whitespace_cells = int(sum((raw[column] != raw[column].str.strip()).sum() for column in raw.columns))
    if whitespace_cells:
        raise DatasetError(f"adult: {whitespace_cells} cells contain surrounding whitespace")
    token_counts: dict[str, dict[str, int]] = {}
    token_row_ranges: dict[str, dict[str, list[int]]] = {}
    for column in raw.columns:
        for token in ADULT_MISSING_TOKENS:
            positions = raw.index[raw[column] == token]
            if len(positions):
                token_counts.setdefault(column, {})[repr(token)] = int(len(positions))
                token_row_ranges.setdefault(column, {})[repr(token)] = [int(positions.min()), int(positions.max())]
    unexpected = set(token_counts) - set(spec.categorical_features)
    if unexpected:
        raise DatasetError(f"adult: missing-value tokens found in non-categorical columns {sorted(unexpected)}")
    unknown_labels = set(raw[spec.target].unique()) - set(ADULT_INCOME_LABELS)
    if unknown_labels:
        raise DatasetError(f"adult: unexpected income labels {sorted(unknown_labels)}")
    cleaned = pd.DataFrame(index=raw.index)
    for column in raw.columns:
        if column == spec.target:
            cleaned[column] = raw[column].map(ADULT_INCOME_LABELS).astype("str")
        elif column in spec.categorical_features:
            cleaned[column] = raw[column].where(~raw[column].isin(ADULT_MISSING_TOKENS)).astype("str")
        else:
            cleaned[column] = pd.to_numeric(raw[column], errors="raise").astype("int64")
    report = {
        "missing_value_tokens": token_counts,
        "missing_value_token_row_ranges": token_row_ranges,
        "question_mark_cells": int((raw == "?").sum().sum()),
        "empty_string_cells": int((raw == "").sum().sum()),
        "raw_income_label_counts": {str(k): int(v) for k, v in raw[spec.target].value_counts().items()},
        "duplicate_rows_raw_strings": int(raw.duplicated().sum()),
        "decisions": [
            "Literal '?' (rows from the original adult.data portion) and empty strings (rows from the original adult.test portion) both mark unknown values in workclass, occupation and native-country; both are normalised to missing.",
            "Income labels with a trailing period ('<=50K.', '>50K.') originate from the adult.test portion and are mapped to '<=50K' and '>50K'.",
            "All 48,842 records are retained; duplicate rows are reported but not removed.",
        ],
    }
    return cleaned, report


def clean_numeric_dataset(config: BenchmarkConfig, spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = read_raw(config, spec)
    non_numeric = [column for column in raw.columns if not pd.api.types.is_numeric_dtype(raw[column])]
    if non_numeric:
        raise DatasetError(f"{spec.name}: unexpected non-numeric columns {non_numeric}")
    if raw.isna().any().any():
        raise DatasetError(f"{spec.name}: unexpected missing values")
    return raw.copy(), {"decisions": ["No cleaning required; all columns are numeric with no missing values."]}


def clean_covertype(config: BenchmarkConfig, spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    cleaned, report = clean_numeric_dataset(config, spec)
    labels = set(cleaned[spec.target].unique())
    if labels != set(range(1, 8)):
        raise DatasetError(f"covertype: unexpected Cover_Type labels {sorted(labels)}")
    binary_columns = [c for c in cleaned.columns if c.startswith(("Wilderness_Area", "Soil_Type"))]
    if not cleaned[binary_columns].isin([0, 1]).all().all():
        raise DatasetError("covertype: indicator columns contain values other than 0/1")
    report["decisions"].append(
        "The original column order (Wilderness_Area1, Soil_Type1-40, Wilderness_Area2-4) is preserved; 54 input features are kept as int64."
    )
    return cleaned, report


def clean_bike_sharing(config: BenchmarkConfig, spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = read_raw(config, spec)
    if raw.isna().any().any():
        raise DatasetError("bike_sharing: unexpected missing values")
    parsed = pd.to_datetime(raw["dteday"], format="%Y-%m-%d", errors="raise")
    if not (parsed.dt.strftime("%Y-%m-%d") == raw["dteday"]).all():
        raise DatasetError("bike_sharing: dteday is not consistently ISO formatted")
    cleaned = raw.copy()
    cleaned["dteday"] = cleaned["dteday"].astype("str")
    leakage_present = sorted({"casual", "registered"} & set(raw.columns))
    report = {
        "leakage_columns_present_in_raw": leakage_present,
        "decisions": [
            "casual and registered sum to cnt and are always excluded from features; the UCI export used here does not contain them.",
            "dteday is stored as an ISO date string and excluded from predictors: its calendar information is already encoded by yr, mnth, weekday, holiday and workingday, and as a 731-level identifier it would let the random split share day-level information between training and test rows.",
            "season, mnth, hr, weekday and weathersit are coded categories and are one-hot encoded.",
        ],
    }
    return cleaned, report


CLEANERS: dict[str, Callable[[BenchmarkConfig, DatasetSpec], tuple[pd.DataFrame, dict[str, Any]]]] = {
    "adult": clean_adult,
    "covertype": clean_covertype,
    "california_housing": clean_numeric_dataset,
    "bike_sharing": clean_bike_sharing,
}


def clean_dataset(config: BenchmarkConfig, name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    spec = config.datasets[name]
    cleaned, report = CLEANERS[name](config, spec)
    cleaned = cleaned.reset_index(drop=True)
    check_raw_shape(spec, cleaned)
    report["duplicate_rows_cleaned"] = int(cleaned.duplicated().sum())
    report["duplicate_policy"] = "retain"
    return cleaned, report


def feature_columns(spec: DatasetSpec, columns: list[str]) -> list[str]:
    excluded = set(spec.excluded_features) | {spec.target}
    return [column for column in columns if column not in excluded]


def split_features(spec: DatasetSpec, columns: list[str]) -> tuple[list[str], list[str]]:
    features = feature_columns(spec, columns)
    categorical = [column for column in features if column in spec.categorical_features]
    numerical = [column for column in features if column not in spec.categorical_features]
    return numerical, categorical

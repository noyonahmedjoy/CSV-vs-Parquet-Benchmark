from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
import pytest

from csv_parquet_benchmark.config import BenchmarkConfig
from csv_parquet_benchmark.conversion import ConversionError, read_format, write_csv, write_parquet
from csv_parquet_benchmark.datasets import clean_dataset
from csv_parquet_benchmark.validation import compare_frames, logical_schema

DATASETS = ["adult", "covertype", "california_housing", "bike_sharing"]


def test_synthetic_round_trip_preserves_values_and_missing(isolated_config: BenchmarkConfig, mixed_frame: pd.DataFrame) -> None:
    csv_path = isolated_config.path("csv_dir") / "mixed.csv"
    parquet_path = isolated_config.path("parquet_dir") / "mixed.parquet"
    write_csv(isolated_config, mixed_frame, csv_path)
    write_parquet(isolated_config, mixed_frame, parquet_path)
    from_csv = read_format(isolated_config, csv_path, "csv")
    from_parquet = read_format(isolated_config, parquet_path, "parquet")
    compare_frames(mixed_frame, from_csv, "csv")
    compare_frames(mixed_frame, from_parquet, "parquet")
    assert from_csv["category"].isna().sum() == mixed_frame["category"].isna().sum()


def test_parquet_uses_snappy_without_index(isolated_config: BenchmarkConfig, mixed_frame: pd.DataFrame) -> None:
    path = isolated_config.path("parquet_dir") / "mixed.parquet"
    write_parquet(isolated_config, mixed_frame, path)
    metadata = pq.ParquetFile(path).metadata
    codecs = {metadata.row_group(0).column(i).compression for i in range(metadata.num_columns)}
    assert codecs == {"SNAPPY"}
    assert pq.read_schema(path).names == list(mixed_frame.columns)


def test_csv_has_no_index_column(isolated_config: BenchmarkConfig, mixed_frame: pd.DataFrame) -> None:
    path = isolated_config.path("csv_dir") / "mixed.csv"
    write_csv(isolated_config, mixed_frame, path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(mixed_frame.columns)


def test_writing_into_raw_directory_is_refused(isolated_config: BenchmarkConfig, mixed_frame: pd.DataFrame) -> None:
    with pytest.raises(ConversionError):
        write_csv(isolated_config, mixed_frame, isolated_config.path("raw_dir") / "adult.csv")
    with pytest.raises(ConversionError):
        write_parquet(isolated_config, mixed_frame, isolated_config.path("raw_dir") / "adult.parquet")


@pytest.mark.usefixtures("require_raw", "require_prepared")
@pytest.mark.parametrize("dataset", DATASETS)
def test_generated_formats_match_cleaned_source(config: BenchmarkConfig, dataset: str) -> None:
    source, _ = clean_dataset(config, dataset)
    csv_frame = read_format(config, config.data_path(dataset, "csv"), "csv")
    parquet_frame = read_format(config, config.data_path(dataset, "parquet"), "parquet")
    assert len(csv_frame) == len(parquet_frame) == len(source)
    assert list(csv_frame.columns) == list(parquet_frame.columns) == list(source.columns)
    assert logical_schema(csv_frame) == logical_schema(parquet_frame) == logical_schema(source)
    assert csv_frame.isna().sum().equals(parquet_frame.isna().sum())
    checks = compare_frames(csv_frame, parquet_frame, dataset)
    assert all(checks.values())
    target = config.datasets[dataset].target
    assert csv_frame[target].equals(source[target])
    assert parquet_frame[target].equals(source[target])

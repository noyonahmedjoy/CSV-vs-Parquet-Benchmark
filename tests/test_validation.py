from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

from csv_parquet_benchmark.config import BenchmarkConfig, ConfigError, validate_locked_config
from csv_parquet_benchmark.conversion import sha256_file
from csv_parquet_benchmark.datasets import clean_dataset
from csv_parquet_benchmark.validation import ValidationError, compare_frames, raw_checksum_path, verify_raw_checksums


@pytest.mark.usefixtures("require_raw")
def test_raw_datasets_exist(config: BenchmarkConfig) -> None:
    missing = [name for name in config.datasets if not config.raw_path(name).exists()]
    assert not missing


@pytest.mark.usefixtures("require_raw")
def test_expected_targets_exist_in_raw_headers(config: BenchmarkConfig) -> None:
    for name, spec in config.datasets.items():
        header = pd.read_csv(config.raw_path(name), nrows=0).columns
        assert spec.target in header, name


@pytest.mark.usefixtures("require_raw")
def test_raw_datasets_are_unchanged(config: BenchmarkConfig) -> None:
    if not raw_checksum_path(config).exists():
        pytest.skip("Raw checksum manifest not created yet; run scripts/prepare_datasets.py")
    verify_raw_checksums(config)


@pytest.mark.usefixtures("require_raw")
def test_cleaning_does_not_modify_raw_files(config: BenchmarkConfig) -> None:
    before = {name: sha256_file(config.raw_path(name)) for name in config.datasets}
    for name in config.datasets:
        if name != "covertype":
            clean_dataset(config, name)
    after = {name: sha256_file(config.raw_path(name)) for name in config.datasets}
    assert before == after


def test_raw_modification_is_detected(isolated_config: BenchmarkConfig) -> None:
    raw_dir = isolated_config.path("raw_dir")
    raw_dir.mkdir(parents=True)
    for spec in isolated_config.datasets.values():
        (raw_dir / spec.raw_file).write_text("a,b\n1,2\n", encoding="utf-8")
    verify_raw_checksums(isolated_config, create_if_missing=True)
    (raw_dir / "adult.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        verify_raw_checksums(isolated_config)


@pytest.mark.usefixtures("require_raw")
def test_adult_missing_value_normalisation(config: BenchmarkConfig) -> None:
    cleaned, report = clean_dataset(config, "adult")
    assert report["question_mark_cells"] == 4262
    assert report["empty_string_cells"] == 2203
    assert int(cleaned.isna().sum().sum()) == 4262 + 2203
    assert set(cleaned["income"].unique()) == {"<=50K", ">50K"}
    assert len(cleaned) == 48842
    assert not cleaned.isin(["?", ""]).any().any()


@pytest.mark.usefixtures("require_raw")
def test_bike_sharing_dates_preserved_as_strings(config: BenchmarkConfig) -> None:
    cleaned, _ = clean_dataset(config, "bike_sharing")
    assert cleaned["dteday"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()


def test_compare_frames_detects_value_change(mixed_frame: pd.DataFrame) -> None:
    altered = mixed_frame.copy()
    altered.loc[3, "real"] = altered.loc[3, "real"] + 1e-12
    with pytest.raises(ValidationError):
        compare_frames(mixed_frame, altered, "altered")


def test_compare_frames_detects_missing_value_change(mixed_frame: pd.DataFrame) -> None:
    altered = mixed_frame.copy()
    first_present = altered["category"].first_valid_index()
    altered.loc[first_present, "category"] = None
    with pytest.raises(ValidationError):
        compare_frames(mixed_frame, altered, "altered")


def test_compare_frames_detects_type_change(mixed_frame: pd.DataFrame) -> None:
    altered = mixed_frame.copy()
    altered["integer"] = altered["integer"].astype("float64")
    with pytest.raises(ValidationError):
        compare_frames(mixed_frame, altered, "altered")


def test_compare_frames_detects_column_order(mixed_frame: pd.DataFrame) -> None:
    with pytest.raises(ValidationError):
        compare_frames(mixed_frame, mixed_frame[list(reversed(mixed_frame.columns))], "reordered")


def test_locked_configuration_rejects_changes(config: BenchmarkConfig) -> None:
    for section, key, value in [
        ("experiment", "measured_runs", 5),
        ("experiment", "random_seed", 7),
        ("storage", "parquet", {"engine": "fastparquet", "compression": "snappy"}),
    ]:
        raw = copy.deepcopy(config.raw)
        raw[section][key] = value
        with pytest.raises(ConfigError):
            validate_locked_config(BenchmarkConfig(raw=raw, root=config.root))


@pytest.mark.usefixtures("require_prepared")
def test_validation_report_passed(config: BenchmarkConfig) -> None:
    path = config.path("metadata_dir") / "validation_report.json"
    if not path.exists():
        pytest.skip("Validation report not generated; run scripts/validate_datasets.py")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert {name: entry["status"] for name, entry in report.items()} == {name: "passed" for name in config.datasets}

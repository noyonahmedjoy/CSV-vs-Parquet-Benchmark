from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

import pandas as pd

from csv_parquet_benchmark.config import BenchmarkConfig


class ConversionError(RuntimeError):
    pass


def ensure_outside_raw(config: BenchmarkConfig, path: Path) -> None:
    raw_dir = config.path("raw_dir").resolve()
    if path.resolve().is_relative_to(raw_dir):
        raise ConversionError(f"Refusing to write inside the raw data directory: {path}")


def write_csv(config: BenchmarkConfig, frame: pd.DataFrame, path: Path) -> None:
    ensure_outside_raw(config, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = config.csv_options
    frame.to_csv(path, index=False, na_rep=options["na_rep"], encoding=options["encoding"], lineterminator="\n")


def write_parquet(config: BenchmarkConfig, frame: pd.DataFrame, path: Path) -> None:
    ensure_outside_raw(config, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = config.parquet_options
    frame.to_parquet(path, engine=options["engine"], compression=options["compression"], index=False)


def read_csv(config: BenchmarkConfig, path: Path) -> pd.DataFrame:
    options = config.csv_options
    return pd.read_csv(path, keep_default_na=False, na_values=[options["na_rep"]], encoding=options["encoding"])


def read_parquet(config: BenchmarkConfig, path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine=config.parquet_options["engine"])


READER_MODULES = {
    "csv": ("pandas.io.parsers",),
    "parquet": ("pyarrow.parquet", "pyarrow.dataset", "pyarrow.pandas_compat", "pandas.io.parquet"),
}


def import_reader_modules(config: BenchmarkConfig, file_format: str) -> None:
    if file_format not in READER_MODULES:
        raise ConversionError(f"Unsupported format: {file_format}")
    for module in READER_MODULES[file_format]:
        importlib.import_module(module)
    if file_format == "parquet":
        importlib.import_module("pandas.io.parquet").get_engine(config.parquet_options["engine"])


def read_format(config: BenchmarkConfig, path: Path, file_format: str) -> pd.DataFrame:
    if file_format == "csv":
        return read_csv(config, path)
    if file_format == "parquet":
        return read_parquet(config, path)
    raise ConversionError(f"Unsupported format: {file_format}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024**2)

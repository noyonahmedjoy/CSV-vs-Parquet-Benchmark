from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from csv_parquet_benchmark.config import BenchmarkConfig, DatasetSpec


class SplitError(ValueError):
    pass


def make_split(spec: DatasetSpec, target: pd.Series, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    positions = np.arange(len(target), dtype=np.int64)
    stratify = target.to_numpy() if spec.task == "classification" else None
    train, test = train_test_split(positions, test_size=test_size, random_state=seed, shuffle=True, stratify=stratify)
    return np.sort(train), np.sort(test)


def split_digest(train: np.ndarray, test: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(train, dtype=np.int64).tobytes())
    digest.update(b"|")
    digest.update(np.asarray(test, dtype=np.int64).tobytes())
    return digest.hexdigest()


def save_split(path: Path, train: np.ndarray, test: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train=train.astype(np.int64), test=test.astype(np.int64))


def load_split(config: BenchmarkConfig, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    path = config.split_path(dataset)
    if not path.exists():
        raise SplitError(f"Split file missing: {path}. Run scripts/generate_splits.py first.")
    with np.load(path) as stored:
        train, test = stored["train"], stored["test"]
    if np.intersect1d(train, test).size:
        raise SplitError(f"{dataset}: training and test indices overlap")
    return train, test

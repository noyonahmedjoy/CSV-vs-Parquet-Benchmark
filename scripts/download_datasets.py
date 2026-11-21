
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

RAW.mkdir(parents=True, exist_ok=True)


def save_uci_dataset(dataset_id, name):
    dataset = fetch_ucirepo(id=dataset_id)

    features = dataset.data.features
    targets = dataset.data.targets

    frame = pd.concat([features, targets], axis=1)

    output_path = RAW / f"{name}.csv"
    frame.to_csv(output_path, index=False)

    metadata = {
        "dataset": name,
        "source": "UCI Machine Learning Repository",
        "uci_id": dataset_id,
        "shape": list(frame.shape),
        "columns": frame.columns.tolist(),
        "feature_columns": features.columns.tolist(),
        "target_columns": targets.columns.tolist(),
        "doi": getattr(dataset.metadata, "doi", None),
        "source_url": getattr(dataset.metadata, "repository_url", None)
    }

    with open(RAW / f"{name}_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print(f"\n{name}")
    print(f"Shape: {frame.shape}")
    print(f"Saved: {output_path}")


def save_california_housing():
    dataset = fetch_california_housing(as_frame=True)
    frame = dataset.frame.copy()

    output_path = RAW / "california_housing.csv"
    frame.to_csv(output_path, index=False)

    metadata = {
        "dataset": "California Housing",
        "source": "Scikit-learn",
        "original_source": "StatLib",
        "shape": list(frame.shape),
        "columns": frame.columns.tolist(),
        "target": "MedHouseVal",
        "description": dataset.DESCR
    }

    with open(
        RAW / "california_housing_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\nCalifornia Housing")
    print(f"Shape: {frame.shape}")
    print(f"Saved: {output_path}")


def main():
    save_uci_dataset(2, "adult")
    save_uci_dataset(31, "covertype")
    save_uci_dataset(275, "bike_sharing")
    save_california_housing()

    print("\nAll four datasets downloaded successfully.")


if __name__ == "__main__":
    main()

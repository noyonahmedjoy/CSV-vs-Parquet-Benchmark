from __future__ import annotations

import json
import sys

from csv_parquet_benchmark.config import load_config
from csv_parquet_benchmark.conversion import read_parquet
from csv_parquet_benchmark.splits import make_split, save_split, split_digest


def main() -> int:
    config = load_config()
    test_size = float(config.experiment["test_size"])
    manifest: dict[str, dict] = {}
    for name, spec in config.datasets.items():
        path = config.data_path(name, "parquet")
        if not path.exists():
            print(f"Prepared dataset missing: {path}. Run scripts/prepare_datasets.py first.")
            return 1
        target = read_parquet(config, path)[spec.target]
        train, test = make_split(spec, target, test_size, config.seed)
        split_path = config.split_path(name)
        save_split(split_path, train, test)
        manifest[name] = {
            "path": split_path.relative_to(config.root).as_posix(),
            "strategy": "stratified" if spec.task == "classification" else "random",
            "random_seed": config.seed,
            "test_size": test_size,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "sha256": split_digest(train, test),
        }
        print(f"{name}: train={len(train):,} test={len(test):,} ({manifest[name]['strategy']})")
    path = config.path("metadata_dir") / "splits.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Split manifest written to {path.relative_to(config.root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

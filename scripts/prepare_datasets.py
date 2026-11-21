from __future__ import annotations

import json
import sys

from csv_parquet_benchmark.config import load_config
from csv_parquet_benchmark.conversion import file_size_mb, sha256_file, write_csv, write_parquet
from csv_parquet_benchmark.datasets import clean_dataset, feature_columns
from csv_parquet_benchmark.validation import profile, verify_raw_checksums


def main() -> int:
    config = load_config()
    raw_checksums = verify_raw_checksums(config, create_if_missing=True)
    manifest: dict[str, dict] = {}
    for name, spec in config.datasets.items():
        print(f"Preparing {name}")
        cleaned, report = clean_dataset(config, name)
        outputs = {}
        for file_format, writer in (("csv", write_csv), ("parquet", write_parquet)):
            path = config.data_path(name, file_format)
            writer(config, cleaned, path)
            outputs[file_format] = {
                "path": path.relative_to(config.root).as_posix(),
                "sha256": sha256_file(path),
                "size_mb": round(file_size_mb(path), 6),
            }
        manifest[name] = {
            "raw_file": spec.raw_file,
            "raw_sha256": raw_checksums[spec.raw_file]["sha256"],
            "task": spec.task,
            "target": spec.target,
            "feature_columns": feature_columns(spec, list(cleaned.columns)),
            "excluded_features": list(spec.excluded_features),
            "categorical_features": list(spec.categorical_features),
            "profile": profile(cleaned, spec.target),
            "cleaning": report,
            "files": outputs,
        }
        summary = manifest[name]["profile"]
        print(
            f"  rows={summary['rows']:,} columns={summary['columns']} missing={summary['missing_total']:,} "
            f"duplicates={summary['duplicate_rows']:,} csv={outputs['csv']['size_mb']:.2f}MB "
            f"parquet={outputs['parquet']['size_mb']:.2f}MB"
        )
    verify_raw_checksums(config)
    path = config.path("metadata_dir") / "prepared_datasets.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest written to {path.relative_to(config.root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import json
import sys

from csv_parquet_benchmark.config import load_config
from csv_parquet_benchmark.conversion import read_format, sha256_file
from csv_parquet_benchmark.datasets import clean_dataset
from csv_parquet_benchmark.validation import (
    ValidationError,
    compare_frames,
    compare_targets,
    profile,
    verify_raw_checksums,
)


def main() -> int:
    config = load_config()
    manifest_path = config.path("metadata_dir") / "prepared_datasets.json"
    if not manifest_path.exists():
        print(f"Prepared dataset manifest not found: {manifest_path}. Run scripts/prepare_datasets.py first.")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report: dict[str, dict] = {}
    failures = 0
    verify_raw_checksums(config)
    for name, spec in config.datasets.items():
        print(f"Validating {name}")
        entry: dict = {}
        try:
            source, _ = clean_dataset(config, name)
            loaded = {}
            for file_format in config.formats:
                path = config.data_path(name, file_format)
                if not path.exists():
                    raise ValidationError(f"Generated file missing: {path}")
                if sha256_file(path) != manifest[name]["files"][file_format]["sha256"]:
                    raise ValidationError(f"{path.name}: checksum differs from the prepared manifest")
                loaded[file_format] = read_format(config, path, file_format)
                entry[f"source_vs_{file_format}"] = compare_frames(source, loaded[file_format], f"{name} source vs {file_format}")
                compare_targets(source[spec.target], loaded[file_format][spec.target], f"{name} {file_format}")
            entry["csv_vs_parquet"] = compare_frames(loaded["csv"], loaded["parquet"], f"{name} csv vs parquet")
            for file_format, frame in loaded.items():
                if profile(frame, spec.target) != manifest[name]["profile"]:
                    raise ValidationError(f"{name} {file_format}: profile differs from the prepared manifest")
            entry["status"] = "passed"
            print("  passed: " + ", ".join(entry["csv_vs_parquet"]))
        except ValidationError as error:
            failures += 1
            entry = {"status": "failed", "error": str(error)}
            print(f"  FAILED: {error}")
        report[name] = entry
    verify_raw_checksums(config)
    report_path = config.path("metadata_dir") / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validation report written to {report_path.relative_to(config.root).as_posix()}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

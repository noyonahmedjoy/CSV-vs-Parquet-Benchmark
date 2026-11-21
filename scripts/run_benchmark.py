from __future__ import annotations

import argparse
import sys

from csv_parquet_benchmark.benchmark import BenchmarkError, run_benchmark
from csv_parquet_benchmark.config import load_config
from csv_parquet_benchmark.validation import ValidationError


def parse_arguments(dataset_names: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the paired CSV vs Parquet benchmark.")
    parser.add_argument("--datasets", nargs="+", choices=dataset_names, default=dataset_names)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="One measured repetition per format without warm-up, written to results/raw/pilot.",
    )
    return parser.parse_args()


def main() -> int:
    config = load_config()
    arguments = parse_arguments(list(config.datasets))
    output_dir = config.path("results_raw_dir")
    repetitions = int(config.experiment["measured_runs"])
    warmups = int(config.experiment["warmup_runs"])
    if arguments.pilot:
        output_dir, repetitions, warmups = output_dir / "pilot", 1, 0
    try:
        runs_path = run_benchmark(config, arguments.datasets, output_dir, repetitions, warmups)
    except (BenchmarkError, ValidationError) as error:
        print(f"Benchmark aborted: {error}")
        return 1
    print(f"Run records: {runs_path.relative_to(config.root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

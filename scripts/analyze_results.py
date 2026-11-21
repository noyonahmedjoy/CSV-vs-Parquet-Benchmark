from __future__ import annotations

import argparse
import sys

from csv_parquet_benchmark.analysis import AnalysisError, run_analysis
from csv_parquet_benchmark.config import load_config
from csv_parquet_benchmark.plotting import generate_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyse recorded benchmark runs and produce tables and figures.")
    parser.add_argument("--pilot", action="store_true", help="Analyse results/raw/pilot into pilot subdirectories.")
    arguments = parser.parse_args()
    config = load_config()
    runs_dir = config.path("results_raw_dir")
    tables_dir, figures_dir = config.path("results_processed_dir"), config.path("figures_dir")
    if arguments.pilot:
        runs_dir, tables_dir, figures_dir = runs_dir / "pilot", tables_dir / "pilot", figures_dir / "pilot"
    try:
        results = run_analysis(config, runs_dir / "benchmark_runs.jsonl", tables_dir)
    except AnalysisError as error:
        print(f"Analysis not performed: {error}")
        return 1
    summary = results["summary"]
    print(
        f"Measured runs analysed: {summary['measured_successful_records']} "
        f"(failed records: {summary['failed_records']}, incomplete groups: {summary['incomplete_groups']})"
    )
    paths = generate_figures(
        results["runs"],
        results["descriptive_statistics"],
        results["storage_comparison"],
        figures_dir,
        config.seed,
        int(config.analysis["bootstrap_resamples"]),
    )
    print(f"Tables written to {tables_dir.relative_to(config.root).as_posix()}")
    print(f"Figures written to {figures_dir.relative_to(config.root).as_posix()}: {len(paths)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

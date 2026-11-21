from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from csv_parquet_benchmark.config import BenchmarkConfig, load_config
from csv_parquet_benchmark.conversion import file_size_mb, sha256_file

THREAD_ENVIRONMENT = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
RECORDED_PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "psutil", "threadpoolctl", "PyYAML", "matplotlib")


class BenchmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunTask:
    run_id: str
    experiment_id: str
    session_id: str
    dataset: str
    model_family: str
    file_format: str
    phase: str
    repetition: int
    order_position: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_plan(config: BenchmarkConfig, datasets: list[str], repetitions: int, warmups: int, session_id: str) -> list[RunTask]:
    experiment_id = config.fingerprint()
    plan: list[RunTask] = []
    for dataset in datasets:
        for family in config.model_families:
            rng = random.Random(f"{config.seed}-{dataset}-{family}")
            orders = [rng.sample(config.formats, len(config.formats)) for _ in range(warmups + repetitions)]
            for index, order in enumerate(orders):
                is_warmup = index < warmups
                repetition = index + 1 if is_warmup else index - warmups + 1
                for position, file_format in enumerate(order, start=1):
                    phase = "warmup" if is_warmup else "measured"
                    suffix = f"warmup{repetition:02d}-{session_id}" if is_warmup else f"rep{repetition:02d}"
                    plan.append(
                        RunTask(
                            run_id=f"{experiment_id}__{dataset}__{family}__{file_format}__{suffix}",
                            experiment_id=experiment_id,
                            session_id=session_id,
                            dataset=dataset,
                            model_family=family,
                            file_format=file_format,
                            phase=phase,
                            repetition=repetition,
                            order_position=position,
                        )
                    )
    return plan


def execute_run(task: RunTask) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
    from threadpoolctl import threadpool_limits

    from csv_parquet_benchmark.conversion import import_reader_modules, read_format
    from csv_parquet_benchmark.memory import current_rss_mb, peak_rss_mb
    from csv_parquet_benchmark.datasets import feature_columns
    from csv_parquet_benchmark.models import build_pipeline
    from csv_parquet_benchmark.splits import load_split

    config = load_config()
    threads = int(config.experiment["cpu_threads"])
    pa.set_cpu_count(threads)
    pa.set_io_thread_count(threads)
    spec = config.datasets[task.dataset]
    path = config.data_path(task.dataset, task.file_format)
    train_index, test_index = load_split(config, task.dataset)
    import_reader_modules(config, task.file_format)

    with threadpool_limits(limits=threads):
        baseline_rss = current_rss_mb()

        start = time.perf_counter()
        frame = read_format(config, path, task.file_format)
        load_time = time.perf_counter() - start

        pipeline = build_pipeline(config, spec, task.model_family, list(frame.columns))
        features = frame[feature_columns(spec, list(frame.columns))]
        target = frame[spec.target]
        x_train, x_test = features.iloc[train_index], features.iloc[test_index]
        y_train, y_test = target.iloc[train_index].to_numpy(), target.iloc[test_index].to_numpy()
        preprocessor, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]

        start = time.perf_counter()
        x_train_transformed = preprocessor.fit_transform(x_train, y_train)
        x_test_transformed = preprocessor.transform(x_test)
        preprocess_time = time.perf_counter() - start

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            start = time.perf_counter()
            model.fit(x_train_transformed, y_train)
            train_time = time.perf_counter() - start
        convergence_warnings = sum(issubclass(item.category, ConvergenceWarning) for item in caught)

        start = time.perf_counter()
        predictions = model.predict(x_test_transformed)
        predict_time = time.perf_counter() - start

        peak_rss = peak_rss_mb()

    metrics: dict[str, float | None] = {"accuracy": None, "f1_macro": None, "mae": None, "rmse": None, "r2": None}
    if spec.task == "classification":
        metrics["accuracy"] = float(accuracy_score(y_test, predictions))
        metrics["f1_macro"] = float(f1_score(y_test, predictions, average="macro"))
    else:
        metrics["mae"] = float(mean_absolute_error(y_test, predictions))
        metrics["rmse"] = float(root_mean_squared_error(y_test, predictions))
        metrics["r2"] = float(r2_score(y_test, predictions))
    estimator_name, _ = config.model_spec(task.model_family, spec.task)

    return {
        "task": spec.task,
        "estimator": estimator_name,
        "file_size_mb": file_size_mb(path),
        "rows": int(len(frame)),
        "train_rows": int(len(train_index)),
        "test_rows": int(len(test_index)),
        "input_features": int(features.shape[1]),
        "transformed_features": int(x_train_transformed.shape[1]),
        "dataframe_memory_mb": float(frame.memory_usage(deep=True).sum() / (1024**2)),
        "load_time_s": load_time,
        "preprocess_time_s": preprocess_time,
        "train_time_s": train_time,
        "predict_time_s": predict_time,
        "total_time_s": load_time + preprocess_time + train_time,
        "baseline_rss_mb": baseline_rss,
        "peak_rss_mb": peak_rss,
        "peak_rss_delta_mb": peak_rss - baseline_rss,
        "convergence_warnings": int(convergence_warnings),
        "prediction_sha256": hashlib.sha256(np.asarray(predictions).astype("U").tobytes()).hexdigest(),
        **metrics,
    }


def run_isolated(task: RunTask) -> dict[str, Any]:
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"), max_tasks_per_child=1) as executor:
        return executor.submit(execute_run, task).result()


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise BenchmarkError(f"{path}: malformed record on line {line_number}; inspect the file before resuming") from error
    return records


def append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def package_versions() -> dict[str, str]:
    versions = {}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def system_information() -> dict[str, Any]:
    import psutil

    frequency = psutil.cpu_freq()
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "cpu_max_mhz": frequency.max if frequency else None,
        "total_memory_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    }


def verify_inputs(config: BenchmarkConfig, datasets: list[str]) -> dict[str, Any]:
    from csv_parquet_benchmark.splits import load_split, split_digest
    from csv_parquet_benchmark.validation import verify_raw_checksums

    metadata_dir = config.path("metadata_dir")
    paths = {name: metadata_dir / f"{name}.json" for name in ("prepared_datasets", "validation_report", "splits")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise BenchmarkError(f"Required metadata missing: {missing}. Run prepare, validate and split scripts first.")
    prepared, validation, splits = (json.loads(paths[name].read_text(encoding="utf-8")) for name in paths)
    verify_raw_checksums(config)
    checksums: dict[str, Any] = {}
    for dataset in datasets:
        if validation.get(dataset, {}).get("status") != "passed":
            raise BenchmarkError(f"{dataset}: integrity validation has not passed")
        for file_format in config.formats:
            path = config.data_path(dataset, file_format)
            if not path.exists():
                raise BenchmarkError(f"Generated file missing: {path}")
            digest = sha256_file(path)
            if digest != prepared[dataset]["files"][file_format]["sha256"]:
                raise BenchmarkError(f"{path.name}: checksum differs from the validated file; re-run preparation and validation")
            checksums[f"{dataset}.{file_format}"] = digest
        train, test = load_split(config, dataset)
        if split_digest(train, test) != splits[dataset]["sha256"]:
            raise BenchmarkError(f"{dataset}: split indices differ from metadata/splits.json")
    return checksums


def run_benchmark(config: BenchmarkConfig, datasets: list[str], output_dir: Path, repetitions: int, warmups: int) -> Path:
    for variable in THREAD_ENVIRONMENT:
        os.environ[variable] = str(config.experiment["cpu_threads"])
    checksums = verify_inputs(config, datasets)
    runs_path = output_dir / "benchmark_runs.jsonl"
    experiment_id = config.fingerprint()
    records = read_records(runs_path)
    foreign = {record["experiment_id"] for record in records} - {experiment_id}
    if foreign:
        raise BenchmarkError(
            f"{runs_path} contains runs from a different configuration {sorted(foreign)}; move it aside before running"
        )
    completed = {r["run_id"] for r in records if r["phase"] == "measured" and r["status"] == "success"}
    attempts: dict[str, int] = {}
    for record in records:
        attempts[record["run_id"]] = max(attempts.get(record["run_id"], 0), record["attempt"])

    session_id = uuid.uuid4().hex[:8]
    plan = build_plan(config, datasets, repetitions, warmups, session_id)
    pending_groups = {(t.dataset, t.model_family) for t in plan if t.phase == "measured" and t.run_id not in completed}
    plan = [
        task
        for task in plan
        if (task.dataset, task.model_family) in pending_groups and (task.phase == "warmup" or task.run_id not in completed)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    session = {
        "session_id": session_id,
        "experiment_id": experiment_id,
        "started_utc": utc_now(),
        "datasets": datasets,
        "repetitions": repetitions,
        "warmups": warmups,
        "planned_runs": len(plan),
        "previously_completed_measured_runs": len(completed),
        "timing_mode": config.experiment["timing_mode"],
        "configuration": config.raw,
        "data_file_sha256": checksums,
        "packages": package_versions(),
        "system": system_information(),
        "thread_environment": {variable: os.environ[variable] for variable in THREAD_ENVIRONMENT},
    }
    (output_dir / f"session_{session_id}.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
    print(f"Session {session_id}: {len(plan)} runs planned, {len(completed)} measured runs already complete")

    for index, task in enumerate(plan, start=1):
        attempt = attempts.get(task.run_id, 0) + 1
        attempts[task.run_id] = attempt
        record: dict[str, Any] = {**asdict(task), "attempt": attempt, "started_utc": utc_now()}
        wall_start = time.perf_counter()
        try:
            record.update(run_isolated(task))
            record["status"] = "success"
            record["error"] = None
        except KeyboardInterrupt:
            record.update({"status": "interrupted", "error": "KeyboardInterrupt", "finished_utc": utc_now()})
            append_record(runs_path, record)
            print("Interrupted; completed runs are preserved and the benchmark can be resumed.")
            raise
        except Exception as error:
            record["status"] = "failed"
            record["error"] = "".join(traceback.format_exception_only(type(error), error)).strip()
        record["wall_time_s"] = time.perf_counter() - wall_start
        record["finished_utc"] = utc_now()
        append_record(runs_path, record)
        status = record["status"] if record["status"] != "success" else f"total={record['total_time_s']:.3f}s"
        print(f"[{index}/{len(plan)}] {task.dataset} {task.model_family} {task.file_format} {task.phase} {task.repetition}: {status}")
    return runs_path

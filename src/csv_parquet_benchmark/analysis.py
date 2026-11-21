from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from csv_parquet_benchmark.config import BenchmarkConfig

TIMING_METRICS = ["load_time_s", "preprocess_time_s", "train_time_s", "predict_time_s", "total_time_s"]
MEMORY_METRICS = ["peak_rss_mb", "peak_rss_delta_mb", "dataframe_memory_mb"]
PREDICTIVE_METRICS = ["accuracy", "f1_macro", "mae", "rmse", "r2"]
GROUP_KEYS = ["dataset", "model_family"]


class AnalysisError(RuntimeError):
    pass


def load_runs(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    if not path.exists():
        raise AnalysisError(f"No benchmark results found at {path}. Run scripts/run_benchmark.py first.")
    records = pd.read_json(path, lines=True)
    if records.empty:
        raise AnalysisError(f"{path} contains no run records.")
    counts = {
        "records": int(len(records)),
        "warmup_records": int((records["phase"] == "warmup").sum()),
        "failed_records": int((records["status"] == "failed").sum()),
        "interrupted_records": int((records["status"] == "interrupted").sum()),
    }
    measured = records[(records["phase"] == "measured") & (records["status"] == "success")].copy()
    duplicated = measured.duplicated("run_id")
    if duplicated.any():
        raise AnalysisError(f"Duplicate successful measurements for run IDs: {sorted(measured.loc[duplicated, 'run_id'])}")
    counts["measured_successful_records"] = int(len(measured))
    if measured.empty:
        raise AnalysisError("No successful measured runs are available; nothing to analyse.")
    return measured, counts


def paired_frame(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = runs.pivot_table(index=[*GROUP_KEYS, "repetition"], columns="file_format", values=metric, aggfunc="first")
    if not {"csv", "parquet"} <= set(wide.columns):
        return pd.DataFrame(columns=[*GROUP_KEYS, "repetition", "csv", "parquet"])
    return wide.dropna(subset=["csv", "parquet"]).reset_index()


def mean_confidence_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    sem = stats.sem(values)
    if sem == 0:
        return float(values.mean()), float(values.mean())
    low, high = stats.t.interval(level, len(values) - 1, loc=values.mean(), scale=sem)
    return float(low), float(high)


def bootstrap_median_interval(values: np.ndarray, level: float, resamples: int, seed: int) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    medians = np.median(values[rng.integers(0, len(values), size=(resamples, len(values)))], axis=1)
    tail = (1 - level) / 2 * 100
    return float(np.percentile(medians, tail)), float(np.percentile(medians, 100 - tail))


def descriptive_statistics(runs: pd.DataFrame, config: BenchmarkConfig) -> pd.DataFrame:
    level = float(config.analysis["confidence_level"])
    rows = []
    metrics = [m for m in TIMING_METRICS + MEMORY_METRICS + PREDICTIVE_METRICS + ["file_size_mb"] if runs[m].notna().any()]
    for (dataset, family, file_format), group in runs.groupby([*GROUP_KEYS, "file_format"]):
        for metric in metrics:
            values = group[metric].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            low, high = mean_confidence_interval(values, level)
            rows.append(
                {
                    "dataset": dataset,
                    "model_family": family,
                    "file_format": file_format,
                    "metric": metric,
                    "n": len(values),
                    "mean": values.mean(),
                    "median": float(np.median(values)),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                    "ci_low": low,
                    "ci_high": high,
                    "min": values.min(),
                    "max": values.max(),
                }
            )
    return pd.DataFrame(rows)


def rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if not len(nonzero):
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    positive, negative = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    adjusted = np.full(len(p_values), np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    if not len(valid):
        return adjusted
    order = valid[np.argsort(p_values[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(valid) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    adjusted = np.full(len(p_values), np.nan)
    valid = ~np.isnan(p_values)
    if valid.any():
        adjusted[valid] = stats.false_discovery_control(p_values[valid], method="bh")
    return adjusted


def paired_tests(runs: pd.DataFrame, config: BenchmarkConfig) -> pd.DataFrame:
    settings = config.analysis
    level, alpha = float(settings["confidence_level"]), float(settings["alpha"])
    primary, secondary = settings["primary_metric"], list(settings["secondary_metrics"])
    rows = []
    for metric in [primary, *secondary]:
        pairs = paired_frame(runs, metric)
        for (dataset, family), group in pairs.groupby(GROUP_KEYS):
            csv, parquet = group["csv"].to_numpy(float), group["parquet"].to_numpy(float)
            differences = parquet - csv
            low, high = bootstrap_median_interval(differences, level, int(settings["bootstrap_resamples"]), config.seed)
            statistic, p_value, note = float("nan"), float("nan"), ""
            if len(differences) < 6:
                note = "fewer than 6 pairs; test not performed"
            elif np.all(differences == 0):
                note = "all paired differences are zero"
            else:
                result = stats.wilcoxon(parquet, csv, alternative="two-sided")
                statistic, p_value = float(result.statistic), float(result.pvalue)
            rows.append(
                {
                    "metric": metric,
                    "family": "primary" if metric == primary else "secondary",
                    "dataset": dataset,
                    "model_family": family,
                    "n_pairs": len(differences),
                    "csv_median": float(np.median(csv)),
                    "parquet_median": float(np.median(parquet)),
                    "median_pct_difference": float((np.median(parquet) - np.median(csv)) / np.median(csv) * 100),
                    "mean_difference": float(differences.mean()),
                    "median_difference": float(np.median(differences)),
                    "median_difference_ci_low": low,
                    "median_difference_ci_high": high,
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                    "rank_biserial": rank_biserial(differences),
                    "note": note,
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        raise AnalysisError("No complete CSV/Parquet pairs are available for paired testing.")
    table["p_adjusted"] = np.nan
    table["correction"] = ""
    for family, method, adjust in (("primary", "holm", holm_adjust), ("secondary", "benjamini-hochberg", bh_adjust)):
        mask = table["family"] == family
        table.loc[mask, "p_adjusted"] = adjust(table.loc[mask, "p_value"].to_numpy(float))
        table.loc[mask, "correction"] = method
    table["significant"] = table["p_adjusted"] < alpha
    return table


def predictive_equivalence(runs: pd.DataFrame, config: BenchmarkConfig) -> pd.DataFrame:
    margins = config.analysis["equivalence_margins"]
    alpha = float(config.analysis["alpha"])
    rows = []
    for metric, margin_spec in margins.items():
        pairs = paired_frame(runs, metric)
        for (dataset, family), group in pairs.groupby(GROUP_KEYS):
            csv, parquet = group["csv"].to_numpy(float), group["parquet"].to_numpy(float)
            differences = parquet - csv
            margin = float(margin_spec["value"]) * (abs(np.mean(csv)) if margin_spec["type"] == "relative" else 1.0)
            if np.ptp(differences) == 0:
                method = "deterministic bound (zero variance in paired differences)"
                p_value = float("nan")
                equivalent = bool(abs(differences[0]) < margin)
            else:
                method = "paired TOST (two one-sided t-tests)"
                lower = stats.ttest_1samp(differences, -margin, alternative="greater").pvalue
                upper = stats.ttest_1samp(differences, margin, alternative="less").pvalue
                p_value = float(max(lower, upper))
                equivalent = p_value < alpha
            rows.append(
                {
                    "dataset": dataset,
                    "model_family": family,
                    "metric": metric,
                    "n_pairs": len(differences),
                    "csv_mean": float(csv.mean()),
                    "parquet_mean": float(parquet.mean()),
                    "max_abs_difference": float(np.abs(differences).max()),
                    "margin_type": margin_spec["type"],
                    "margin": margin,
                    "method": method,
                    "tost_p_value": p_value,
                    "equivalent_within_margin": equivalent,
                }
            )
    return pd.DataFrame(rows)


def prediction_identity(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, family), group in runs.groupby(GROUP_KEYS):
        hashes = group.groupby("file_format")["prediction_sha256"].agg(lambda values: sorted(set(values)))
        rows.append(
            {
                "dataset": dataset,
                "model_family": family,
                "distinct_prediction_sets": len({h for values in hashes for h in values}),
                "identical_across_formats_and_runs": len({h for values in hashes for h in values}) == 1,
            }
        )
    return pd.DataFrame(rows)


def storage_comparison(config: BenchmarkConfig) -> pd.DataFrame:
    manifest_path = config.path("metadata_dir") / "prepared_datasets.json"
    if not manifest_path.exists():
        raise AnalysisError(f"Prepared dataset manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for dataset, entry in manifest.items():
        csv_mb, parquet_mb = entry["files"]["csv"]["size_mb"], entry["files"]["parquet"]["size_mb"]
        rows.append(
            {
                "dataset": dataset,
                "rows": entry["profile"]["rows"],
                "columns": entry["profile"]["columns"],
                "csv_mb": csv_mb,
                "parquet_mb": parquet_mb,
                "parquet_to_csv_ratio": parquet_mb / csv_mb,
                "size_reduction_pct": (1 - parquet_mb / csv_mb) * 100,
            }
        )
    return pd.DataFrame(rows)


def ratio_summary(descriptive: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    medians = descriptive[descriptive["metric"].isin(TIMING_METRICS + MEMORY_METRICS)].pivot_table(
        index=[*GROUP_KEYS, "metric"], columns="file_format", values="median"
    )
    medians = medians.dropna(subset=["csv", "parquet"]).reset_index()
    medians["ratio"] = medians["parquet"] / medians["csv"]
    grouped = medians.groupby(by)
    return pd.DataFrame(
        {
            "groups": grouped.size(),
            "geometric_mean_parquet_to_csv_ratio": grouped["ratio"].apply(lambda r: float(np.exp(np.log(r).mean()))),
            "groups_parquet_lower": grouped["ratio"].apply(lambda r: int((r < 1).sum())),
        }
    ).reset_index()


def dataset_level(runs: pd.DataFrame, storage: pd.DataFrame) -> pd.DataFrame:
    load = runs.groupby(["dataset", "file_format"])["load_time_s"].agg(["count", "median", "mean", "std"]).unstack("file_format")
    load.columns = [f"load_time_{stat}_{fmt}" for stat, fmt in load.columns]
    return storage.merge(load.reset_index(), on="dataset", how="left")


def run_analysis(config: BenchmarkConfig, runs_path: Path, output_dir: Path) -> dict[str, Any]:
    runs, counts = load_runs(runs_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptive = descriptive_statistics(runs, config)
    storage = storage_comparison(config)
    tables = {
        "descriptive_statistics": descriptive,
        "paired_tests": paired_tests(runs, config),
        "predictive_equivalence": predictive_equivalence(runs, config),
        "prediction_identity": prediction_identity(runs),
        "storage_comparison": storage,
        "dataset_level": dataset_level(runs, storage),
        "model_level": ratio_summary(descriptive, ["model_family", "metric"]),
        "format_level": ratio_summary(descriptive, ["metric"]),
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    expected = int(config.experiment["measured_runs"])
    completeness = runs.groupby([*GROUP_KEYS, "file_format"]).size().rename("measured_runs").reset_index()
    completeness["complete"] = completeness["measured_runs"] >= expected
    completeness.to_csv(output_dir / "run_completeness.csv", index=False)
    summary = {"source": runs_path.as_posix(), **counts, "incomplete_groups": int((~completeness["complete"]).sum())}
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"runs": runs, "summary": summary, **tables}

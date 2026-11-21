from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from csv_parquet_benchmark.analysis import bootstrap_median_interval

FORMAT_STYLE = {
    "csv": {"label": "CSV", "color": "#2a78d6", "hatch": ""},
    "parquet": {"label": "Parquet (Snappy)", "color": "#eb6834", "hatch": "//"},
}
DATASET_LABELS = {
    "adult": "Adult",
    "covertype": "Covertype",
    "california_housing": "California\nHousing",
    "bike_sharing": "Bike\nSharing",
}
MODEL_LABELS = {"linear": "Linear models", "random_forest": "Random Forest"}
TEXT_COLOR = "#2b2b2b"
GRID_COLOR = "#d9d9d9"
DPI = 300

METRIC_FIGURES = {
    "load_time_s": ("02_load_time.png", "Data-loading time (file to DataFrame)", "Time (s, log scale)", True),
    "preprocess_time_s": ("03_preprocessing_time.png", "Preprocessing time (fit + transform)", "Time (s, log scale)", True),
    "train_time_s": ("04_training_time.png", "Model-training time", "Time (s, log scale)", True),
    "total_time_s": ("05_total_pipeline_time.png", "Total pipeline time (load + preprocess + train)", "Time (s, log scale)", True),
    "peak_rss_mb": ("06_peak_memory.png", "Peak process memory (resident set)", "Peak RSS (MB)", False),
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "#8c8c8c",
            "axes.labelcolor": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
        }
    )


def style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)


def ordered_datasets(frame: pd.DataFrame) -> list[str]:
    return [name for name in DATASET_LABELS if name in set(frame["dataset"])]


def add_figure_legend(figure: plt.Figure, axis: plt.Axes) -> None:
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.06))


def save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path


def plot_file_sizes(storage: pd.DataFrame, output_dir: Path) -> Path:
    datasets = ordered_datasets(storage)
    indexed = storage.set_index("dataset").loc[datasets]
    positions = np.arange(len(datasets))
    width = 0.38
    figure, axis = plt.subplots(figsize=(7, 4))
    for offset, file_format in ((-width / 2, "csv"), (width / 2, "parquet")):
        style = FORMAT_STYLE[file_format]
        values = indexed[f"{file_format}_mb"].to_numpy()
        bars = axis.bar(positions + offset, values, width - 0.03, color=style["color"], hatch=style["hatch"],
                        edgecolor="white", linewidth=0.8, label=style["label"])
        axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=2, fontsize=8, color=TEXT_COLOR)
    axis.set_yscale("log")
    axis.set_xticks(positions, [DATASET_LABELS[d] for d in datasets])
    axis.set_ylabel("File size (MB, log scale)")
    axis.set_title("On-disk file size: CSV vs Parquet")
    style_axis(axis)
    figure.tight_layout()
    add_figure_legend(figure, axis)
    return save(figure, output_dir / "01_file_size.png")


def plot_metric(runs: pd.DataFrame, metric: str, output_dir: Path, seed: int, resamples: int) -> Path:
    filename, title, ylabel, log_scale = METRIC_FIGURES[metric]
    families = [f for f in MODEL_LABELS if f in set(runs["model_family"])]
    datasets = ordered_datasets(runs)
    figure, axes = plt.subplots(1, len(families), figsize=(5.2 * len(families), 4.2), sharey=log_scale, squeeze=False)
    rng = np.random.default_rng(seed)
    width = 0.38
    for axis, family in zip(axes[0], families):
        subset = runs[runs["model_family"] == family]
        positions = np.arange(len(datasets))
        for offset, file_format in ((-width / 2, "csv"), (width / 2, "parquet")):
            style = FORMAT_STYLE[file_format]
            medians, lower, upper = [], [], []
            for index, dataset in enumerate(datasets):
                values = subset[(subset["dataset"] == dataset) & (subset["file_format"] == file_format)][metric].dropna().to_numpy(float)
                median = float(np.median(values)) if len(values) else np.nan
                low, high = bootstrap_median_interval(values, 0.95, resamples, seed) if len(values) else (np.nan, np.nan)
                medians.append(median)
                lower.append(median - low if np.isfinite(low) else 0.0)
                upper.append(high - median if np.isfinite(high) else 0.0)
                jitter = rng.uniform(-width * 0.25, width * 0.25, len(values))
                axis.scatter(np.full(len(values), positions[index] + offset) + jitter, values, s=9, color=TEXT_COLOR,
                             alpha=0.55, linewidths=0, zorder=3)
            axis.bar(positions + offset, medians, width - 0.03, color=style["color"], hatch=style["hatch"],
                     edgecolor="white", linewidth=0.8, label=style["label"], alpha=0.9, zorder=2)
            axis.errorbar(positions + offset, medians, yerr=[lower, upper], fmt="none", ecolor=TEXT_COLOR,
                          elinewidth=1, capsize=3, zorder=4)
        if log_scale:
            axis.set_yscale("log")
        axis.set_xticks(positions, [DATASET_LABELS[d] for d in datasets])
        axis.set_title(MODEL_LABELS[family])
        style_axis(axis)
    axes[0][0].set_ylabel(ylabel)
    figure.tight_layout()
    add_figure_legend(figure, axes[0][0])
    figure.suptitle(f"{title}\nBars: median; error bars: 95% bootstrap CI of the median; dots: individual runs", fontsize=11)
    figure.tight_layout()
    return save(figure, output_dir / filename)


def plot_predictive_performance(descriptive: pd.DataFrame, output_dir: Path) -> Path:
    panels = [("f1_macro", "Classification: macro F1 (higher is better)"), ("r2", "Regression: $R^2$ (higher is better)")]
    panels = [(m, t) for m, t in panels if (descriptive["metric"] == m).any()]
    figure, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), squeeze=False)
    width = 0.38
    for axis, (metric, title) in zip(axes[0], panels):
        subset = descriptive[descriptive["metric"] == metric]
        groups = [(d, f) for d in DATASET_LABELS for f in MODEL_LABELS if ((subset["dataset"] == d) & (subset["model_family"] == f)).any()]
        positions = np.arange(len(groups))
        for offset, file_format in ((-width / 2, "csv"), (width / 2, "parquet")):
            style = FORMAT_STYLE[file_format]
            values = [
                float(subset[(subset["dataset"] == d) & (subset["model_family"] == f) & (subset["file_format"] == file_format)]["mean"].iloc[0])
                for d, f in groups
            ]
            axis.bar(positions + offset, values, width - 0.03, color=style["color"], hatch=style["hatch"],
                     edgecolor="white", linewidth=0.8, label=style["label"])
        axis.set_xticks(positions, [f"{DATASET_LABELS[d]}\n{'Linear' if f == 'linear' else 'RF'}" for d, f in groups], fontsize=8)
        axis.set_title(title)
        axis.set_ylabel("Macro F1" if metric == "f1_macro" else "$R^2$")
        axis.set_ylim(0, 1)
        style_axis(axis)
    figure.suptitle("Predictive performance on the fixed 20% test split (mean over measured runs)", fontsize=11)
    figure.tight_layout()
    add_figure_legend(figure, axes[0][0])
    return save(figure, output_dir / "07_model_performance.png")


def generate_figures(runs: pd.DataFrame, descriptive: pd.DataFrame, storage: pd.DataFrame, output_dir: Path,
                     seed: int, resamples: int) -> list[Path]:
    apply_style()
    paths = [plot_file_sizes(storage, output_dir)]
    paths.extend(plot_metric(runs, metric, output_dir, seed, resamples) for metric in METRIC_FIGURES)
    paths.append(plot_predictive_performance(descriptive, output_dir))
    return paths

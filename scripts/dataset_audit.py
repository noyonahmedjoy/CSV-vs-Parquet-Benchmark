
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "results" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "adult": {
        "file": "adult.csv",
        "task": "classification",
        "target": "income",
        "primary": True,
        "potential_leakage": []
    },
    "covertype": {
        "file": "covertype.csv",
        "task": "classification",
        "target": "Cover_Type",
        "primary": True,
        "potential_leakage": []
    },
    "california_housing": {
        "file": "california_housing.csv",
        "task": "regression",
        "target": "MedHouseVal",
        "primary": True,
        "potential_leakage": []
    },
    "bike_sharing": {
        "file": "bike_sharing.csv",
        "task": "regression",
        "target": "cnt",
        "primary": True,
        "potential_leakage": ["casual", "registered"]
    },
    "student_success": {
        "file": "student_success_dataset_1M.csv",
        "task": "optional",
        "target": ["Passed", "FinalGrade"],
        "primary": False,
        "potential_leakage": []
    }
}


def inspect_dataset(name, config):
    path = RAW / config["file"]

    if not path.exists():
        print(f"MISSING: {config['file']}")
        return None, None

    df = pd.read_csv(path, low_memory=False)

    targets = config["target"]
    if isinstance(targets, str):
        targets = [targets]

    target_status = {
        target: target in df.columns
        for target in targets
    }

    duplicate_count = int(df.duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    question_mark_total = int(
        df.astype("string").eq("?").sum().sum()
    )

    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    leakage_columns = [
        column
        for column in config["potential_leakage"]
        if column in df.columns
    ]

    summary = {
        "dataset": name,
        "file": config["file"],
        "primary": config["primary"],
        "task": config["task"],
        "rows": len(df),
        "columns": len(df.columns),
        "file_size_mb": round(
            path.stat().st_size / (1024 ** 2), 3
        ),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 3
        ),
        "missing_values": missing_total,
        "question_mark_values": question_mark_total,
        "duplicate_rows": duplicate_count,
        "constant_columns": constant_columns,
        "targets": target_status,
        "potential_leakage_columns": leakage_columns,
        "column_names": df.columns.tolist()
    }

    column_records = []

    for column in df.columns:
        series = df[column]

        record = {
            "dataset": name,
            "column": column,
            "dtype": str(series.dtype),
            "missing_values": int(series.isna().sum()),
            "missing_percentage": round(
                series.isna().mean() * 100, 4
            ),
            "question_mark_values": int(
                series.astype("string").eq("?").sum()
            ),
            "unique_values": int(series.nunique(dropna=True)),
            "is_constant": series.nunique(dropna=False) <= 1,
            "is_target": column in targets,
            "is_potential_leakage": column in leakage_columns
        }

        if pd.api.types.is_numeric_dtype(series):
            record["minimum"] = (
                float(series.min()) if series.notna().any() else None
            )
            record["maximum"] = (
                float(series.max()) if series.notna().any() else None
            )
            record["mean"] = (
                float(series.mean()) if series.notna().any() else None
            )
            record["standard_deviation"] = (
                float(series.std()) if series.notna().any() else None
            )
        else:
            record["minimum"] = None
            record["maximum"] = None
            record["mean"] = None
            record["standard_deviation"] = None

        column_records.append(record)

    target_distributions = {}

    for target in targets:
        if target not in df.columns:
            continue

        counts = df[target].value_counts(dropna=False).head(20)

        target_distributions[target] = {
            str(key): int(value)
            for key, value in counts.items()
        }

    summary["target_distributions"] = target_distributions

    return summary, column_records


def main():
    summaries = []
    all_columns = []

    for name, config in DATASETS.items():
        print(f"\nAuditing: {name}")

        summary, columns = inspect_dataset(name, config)

        if summary is None:
            continue

        summaries.append(summary)
        all_columns.extend(columns)

        print(f"Rows: {summary['rows']:,}")
        print(f"Columns: {summary['columns']}")
        print(f"Missing values: {summary['missing_values']:,}")
        print(f"Question marks: {summary['question_mark_values']:,}")
        print(f"Duplicate rows: {summary['duplicate_rows']:,}")
        print(f"Targets: {summary['targets']}")
        print(
            f"Potential leakage: "
            f"{summary['potential_leakage_columns']}"
        )

    summary_df = pd.DataFrame([
        {
            key: value
            for key, value in item.items()
            if key not in [
                "column_names",
                "target_distributions"
            ]
        }
        for item in summaries
    ])

    columns_df = pd.DataFrame(all_columns)

    summary_df.to_csv(
        OUTPUT / "dataset_audit_summary.csv",
        index=False
    )

    columns_df.to_csv(
        OUTPUT / "dataset_audit_columns.csv",
        index=False
    )

    with open(
        OUTPUT / "dataset_audit_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summaries,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nAudit completed.")
    print(f"Datasets inspected: {len(summaries)}")
    print(f"Reports saved in: {OUTPUT}")


if __name__ == "__main__":
    main()

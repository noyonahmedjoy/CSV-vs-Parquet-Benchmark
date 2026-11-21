
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

datasets = [
    "adult.csv",
    "covertype.csv",
    "california_housing.csv",
    "bike_sharing.csv"
]

for filename in datasets:
    path = RAW / filename

    if not path.exists():
        print(f"MISSING: {filename}")
        continue

    df = pd.read_csv(path)

    print(f"\n{filename}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"File size: {path.stat().st_size / (1024 ** 2):.2f} MB")
    print(f"Missing values: {df.isna().sum().sum():,}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print(f"Columns: {df.columns.tolist()}")

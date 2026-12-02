import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

datasets = [
    "dataset3_100k.csv",
    "dataset4_100k.csv",
    "dataset5_100k.csv",
]

keywords = [
    "id",
    "time",
    "date",
    "timestamp",
    "seq",
    "sequence",
    "scenario",
    "case",
    "sample",
    "index",
    "group",
    "device",
]

for filename in datasets:

    path = DATA_DIR / filename

    print()
    print("=" * 90)
    print(filename)
    print("=" * 90)

    header = pd.read_csv(path, nrows=0)
    columns = header.columns.tolist()

    matching = []

    for col in columns:
        name = col.lower()

        if any(keyword in name for keyword in keywords):
            matching.append(col)

    print(f"Matching columns: {len(matching)}")
    print()

    for col in matching:

        try:
            series = pd.read_csv(
                path,
                usecols=[col]
            )[col]

            print(
                f"{col:<60} "
                f"unique={series.nunique(dropna=False):>8,} "
                f"dtype={series.dtype}"
            )

        except Exception as e:
            print(f"{col:<60} ERROR: {e}")

print()
print("=" * 90)
print("CHECK COMPLETED")
print("=" * 90)
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

datasets = [
    "dataset2_100k.csv",
    "dataset3_100k.csv",
    "dataset4_100k.csv",
    "dataset5_100k.csv",
]

print()
print("=" * 80)
print("DATASET LABEL TRANSITION ANALYSIS")
print("=" * 80)

for filename in datasets:

    path = DATA_DIR / filename

    print()
    print(f"Dataset: {filename}")

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        continue

    df = pd.read_csv(path, usecols=["Label"])

    labels = df["Label"].to_numpy()

    transitions = (labels[1:] != labels[:-1]).sum()
    transition_percent = transitions / (len(labels) - 1) * 100

    runs = 1 + transitions

    print(f"Rows                 : {len(labels):,}")
    print(f"Label 0              : {(labels == 0).sum():,}")
    print(f"Label 1              : {(labels == 1).sum():,}")
    print(f"Label transitions    : {transitions:,}")
    print(f"Transition percentage: {transition_percent:.4f}%")
    print(f"Number of runs       : {runs:,}")

print()
print("=" * 80)
print("ANALYSIS COMPLETED")
print("=" * 80)
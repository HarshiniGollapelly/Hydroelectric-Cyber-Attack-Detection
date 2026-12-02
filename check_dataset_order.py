# ==============================================================
# DATASET ORDER / LABEL STRUCTURE AUDIT
# ==============================================================
#
# READ-ONLY.
# Does NOT modify any files.
#
# Checks whether cleaned_dataset.csv is ordered by Label
# and compares the label-transition structure of the complete
# cleaned dataset.
# ==============================================================

from pathlib import Path
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_dataset.csv"
)


print()
print("=" * 75)
print("DATASET ORDER / LABEL STRUCTURE AUDIT")
print("=" * 75)

print()
print("Dataset:")
print(DATASET_PATH)

print()
print("READ-ONLY: No files will be modified.")

print()
print("=" * 75)


# ==============================================================
# LOAD ONLY LABEL + ID
# ==============================================================

print()
print("Loading Id and Label only...")

df = pd.read_csv(
    DATASET_PATH,
    usecols=["Id", "Label"]
)

print()
print("Shape:", df.shape)


# ==============================================================
# LABEL COUNTS
# ==============================================================

print()
print("=" * 75)
print("1. LABEL DISTRIBUTION")
print("=" * 75)

print()

print(
    df["Label"].value_counts(
        dropna=False
    ).sort_index()
)


# ==============================================================
# LABEL TRANSITIONS
# ==============================================================

labels = df["Label"].to_numpy()

transitions = (
    labels[1:]
    != labels[:-1]
)

transition_count = int(
    transitions.sum()
)

transition_rate = (
    transition_count
    / (len(labels) - 1)
)


print()
print("=" * 75)
print("2. LABEL TRANSITIONS")
print("=" * 75)

print()

print(
    "Total rows:",
    len(labels)
)

print(
    "Label transitions:",
    transition_count
)

print(
    "Transition rate:",
    f"{transition_rate * 100:.6f}%"
)


# ==============================================================
# RUN LENGTHS
# ==============================================================

print()
print("=" * 75)
print("3. LABEL RUN LENGTHS")
print("=" * 75)


change_points = np.where(
    transitions
)[0] + 1

run_starts = np.r_[
    0,
    change_points
]

run_ends = np.r_[
    change_points,
    len(labels)
]

run_lengths = (
    run_ends
    - run_starts
)

run_labels = labels[
    run_starts
]


print()
print(
    "Number of runs:",
    len(run_lengths)
)

print(
    "Minimum run length:",
    int(run_lengths.min())
)

print(
    "Maximum run length:",
    int(run_lengths.max())
)

print(
    "Mean run length:",
    f"{run_lengths.mean():.4f}"
)

print(
    "Median run length:",
    f"{np.median(run_lengths):.4f}"
)


# ==============================================================
# RUN LENGTH BY LABEL
# ==============================================================

print()
print("Run-length statistics by label:")
print()

for label in sorted(
    np.unique(run_labels)
):

    lengths = run_lengths[
        run_labels == label
    ]

    print(
        f"Label {label}:"
    )

    print(
        f"  Number of runs : {len(lengths)}"
    )

    print(
        f"  Min            : {int(lengths.min())}"
    )

    print(
        f"  Max            : {int(lengths.max())}"
    )

    print(
        f"  Mean           : {lengths.mean():.4f}"
    )

    print(
        f"  Median         : {np.median(lengths):.4f}"
    )


# ==============================================================
# FIRST / LAST LABELS
# ==============================================================

print()
print("=" * 75)
print("4. LABEL ORDER")
print("=" * 75)

print()

print(
    "First 100 labels:"
)

print(
    "".join(
        str(int(x))
        for x in labels[:100]
    )
)

print()

print(
    "Last 100 labels:"
)

print(
    "".join(
        str(int(x))
        for x in labels[-100:]
    )
)


# ==============================================================
# FIRST 20 RUNS
# ==============================================================

print()
print("First 20 label runs:")
print()

for i in range(
    min(20, len(run_lengths))
):

    print(
        f"Run {i + 1:02d}: "
        f"Label={run_labels[i]} "
        f"Length={run_lengths[i]}"
    )


# ==============================================================
# LABEL SORTING CHECK
# ==============================================================

print()
print("=" * 75)
print("5. LABEL SORTING CHECK")
print("=" * 75)

# If labels are completely grouped as:
#
# 00000...00011111...111
#
# there will be only one 0->1 transition
# and no 1->0 transition.

zero_to_one = int(
    np.sum(
        (labels[:-1] == 0)
        & (labels[1:] == 1)
    )
)

one_to_zero = int(
    np.sum(
        (labels[:-1] == 1)
        & (labels[1:] == 0)
    )
)

print()
print(
    "0 -> 1 transitions:",
    zero_to_one
)

print(
    "1 -> 0 transitions:",
    one_to_zero
)


# ==============================================================
# LABEL POSITION CHECK
# ==============================================================

print()
print("=" * 75)
print("6. LABEL POSITION")
print("=" * 75)

zero_positions = np.where(
    labels == 0
)[0]

one_positions = np.where(
    labels == 1
)[0]

print()

print(
    "Label 0 first position:",
    int(zero_positions[0])
)

print(
    "Label 0 last position:",
    int(zero_positions[-1])
)

print(
    "Label 1 first position:",
    int(one_positions[0])
)

print(
    "Label 1 last position:",
    int(one_positions[-1])
)


# ==============================================================
# SIMPLE SORTEDNESS TEST
# ==============================================================

is_non_decreasing = (
    np.all(
        labels[:-1]
        <= labels[1:]
    )
)

is_non_increasing = (
    np.all(
        labels[:-1]
        >= labels[1:]
    )
)

print()
print(
    "Labels sorted 0 -> 1:",
    is_non_decreasing
)

print(
    "Labels sorted 1 -> 0:",
    is_non_increasing
)


# ==============================================================
# ID ORDER
# ==============================================================

ids = df["Id"].to_numpy()

id_transitions = (
    ids[1:] != ids[:-1]
)

print()
print("=" * 75)
print("7. ID STRUCTURE")
print("=" * 75)

print()

print(
    "Unique Id values:",
    df["Id"].nunique()
)

print(
    "Duplicate Id rows:",
    len(df)
    - df["Id"].nunique()
)

print(
    "Id transition rate:",
    f"{id_transitions.mean() * 100:.6f}%"
)


# ==============================================================
# LABEL CHANGE vs ID CHANGE
# ==============================================================

print()
print("=" * 75)
print("8. LABEL / ID RELATIONSHIP")
print("=" * 75)

print()

print(
    "Id-label correlation:",
    f"{df['Id'].corr(df['Label']):.8f}"
)


# ==============================================================
# SEQUENCE STRUCTURE
# ==============================================================

print()
print("=" * 75)
print("9. SEQUENCE-10 LABEL STRUCTURE")
print("=" * 75)

sequence_length = 10

if len(labels) >= sequence_length:

    windows = np.lib.stride_tricks.sliding_window_view(
        labels,
        sequence_length
    )

    pure_zero = np.sum(
        np.all(
            windows == 0,
            axis=1
        )
    )

    pure_one = np.sum(
        np.all(
            windows == 1,
            axis=1
        )
    )

    mixed = len(windows) - pure_zero - pure_one

    print()

    print(
        "Total sequence-10 windows:",
        len(windows)
    )

    print(
        "Pure label-0 windows:",
        int(pure_zero)
    )

    print(
        "Pure label-1 windows:",
        int(pure_one)
    )

    print(
        "Mixed-label windows:",
        int(mixed)
    )

    print()

    print(
        "Pure windows percentage:",
        f"{(pure_zero + pure_one) / len(windows) * 100:.4f}%"
    )

    print(
        "Mixed windows percentage:",
        f"{mixed / len(windows) * 100:.4f}%"
    )


# ==============================================================
# FINAL INTERPRETATION
# ==============================================================

print()
print("=" * 75)
print("AUDIT COMPLETE")
print("=" * 75)

print()
print("No files were modified.")

print()
print(
    "Use this output to determine whether "
    "cleaned_dataset.csv has a fundamentally different "
    "label ordering from Dataset 3/4/5."
)

print()
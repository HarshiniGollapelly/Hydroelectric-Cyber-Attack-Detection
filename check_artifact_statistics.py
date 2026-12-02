# ==============================================================
# TRAINING ARTIFACT STATISTICS AUDIT
# ==============================================================
#
# READ-ONLY.
#
# Checks whether:
#   1. scaler_lstm_260.pkl matches the first 80,000 rows
#      of cleaned_dataset.csv
#   2. train_medians_lstm_260.pkl matches the first 80,000 rows
#   3. cleaned_dataset.csv is already numeric/clean
#   4. Id is included in the scaler/training features
#
# NO FILES ARE MODIFIED.
# ==============================================================

from pathlib import Path
import pickle
import numpy as np
import pandas as pd


# ==============================================================
# PATHS
# ==============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_dataset.csv"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "scaler_lstm_260.pkl"
)

MEDIANS_PATH = (
    PROJECT_ROOT
    / "models"
    / "train_medians_lstm_260.pkl"
)

FEATURE_NAMES_PATH = (
    PROJECT_ROOT
    / "models"
    / "lstm_feature_names_260.pkl"
)

TRAIN_ROWS = 80000
EXPECTED_FEATURES = 260


# ==============================================================
# TOLERANCES
# ==============================================================

# Exact/near-exact comparison tolerance.
#
# Small floating-point differences are normal.
# Large differences indicate that the artifact was probably
# created from different data.
#
SCALER_TOLERANCE = 1e-5
MEDIAN_TOLERANCE = 1e-5


# ==============================================================
# HELPERS
# ==============================================================

def result(name, passed, details=""):
    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if details:
        print(f"       {details}")


def relative_difference(a, b):
    denominator = np.maximum(
        np.abs(b),
        1e-12
    )

    return np.abs(a - b) / denominator


# ==============================================================
# HEADER
# ==============================================================

print()
print("=" * 78)
print("TRAINING ARTIFACT STATISTICS AUDIT")
print("=" * 78)

print()
print("Project:")
print(PROJECT_ROOT)

print()
print("Dataset:")
print(DATASET_PATH)

print()
print("Training rows checked:")
print(TRAIN_ROWS)

print()
print("IMPORTANT: This script is READ-ONLY.")
print("No project files will be modified.")

print()
print("=" * 78)


# ==============================================================
# CHECK FILES
# ==============================================================

print()
print("CHECK 0 - REQUIRED FILES")
print("-" * 78)

required = [
    DATASET_PATH,
    SCALER_PATH,
    MEDIANS_PATH,
    FEATURE_NAMES_PATH,
]

for path in required:

    if path.exists():

        result(
            path.name,
            True,
            str(path),
        )

    else:

        result(
            path.name,
            False,
            f"Missing: {path}",
        )

        raise SystemExit(
            "Required file missing."
        )


# ==============================================================
# LOAD FEATURE NAMES
# ==============================================================

print()
print("=" * 78)
print("CHECK 1 - FEATURE CONFIGURATION")
print("=" * 78)

with open(
    FEATURE_NAMES_PATH,
    "rb",
) as f:

    feature_names = list(
        pickle.load(f)
    )


result(
    "260 deployment feature names loaded",
    len(feature_names) == EXPECTED_FEATURES,
    f"Found {len(feature_names)}",
)


# ==============================================================
# READ DATASET
# ==============================================================

print()
print("=" * 78)
print("CHECK 2 - LOAD CLEANED DATASET")
print("=" * 78)

print()
print("Loading cleaned_dataset.csv...")

df = pd.read_csv(
    DATASET_PATH
)

print()
print(
    "Dataset shape:",
    df.shape,
)


# ==============================================================
# BASIC DATASET CHECKS
# ==============================================================

dataset_feature_names = [
    c
    for c in df.columns
    if c != "Label"
]

result(
    "Dataset contains 260 features",
    len(dataset_feature_names) == EXPECTED_FEATURES,
    f"Found {len(dataset_feature_names)}",
)

result(
    "Dataset feature order matches artifact",
    dataset_feature_names == feature_names,
)


result(
    "Label column exists",
    "Label" in df.columns,
)


if "Label" not in df.columns:
    raise SystemExit("Label column missing.")


# ==============================================================
# CHECK DATASET SIZE
# ==============================================================

print()
print("-" * 78)
print("DATASET SIZE")
print("-" * 78)

print()
print(
    "Rows:",
    len(df),
)

print(
    "Columns:",
    len(df.columns),
)

result(
    "Dataset has at least 80,000 rows",
    len(df) >= TRAIN_ROWS,
    f"Rows available: {len(df)}",
)


if len(df) < TRAIN_ROWS:
    raise SystemExit(
        "Dataset has fewer than 80,000 rows."
    )


# ==============================================================
# CHECK DTYPE / NUMERIC STATUS
# ==============================================================

print()
print("=" * 78)
print("CHECK 3 - CLEANED DATASET NUMERIC STATUS")
print("=" * 78)

X = df[
    feature_names
]

non_numeric_columns = [
    c
    for c in X.columns
    if not pd.api.types.is_numeric_dtype(X[c])
]

result(
    "All 260 features are numeric",
    len(non_numeric_columns) == 0,
    (
        "All features are numeric."
        if not non_numeric_columns
        else str(non_numeric_columns)
    ),
)


# ==============================================================
# MISSING / INF CHECK
# ==============================================================

print()
print("-" * 78)
print("MISSING / INFINITE VALUES")
print("-" * 78)

missing_total = int(
    X.isna().sum().sum()
)

print()
print(
    "Total NaN values:",
    missing_total,
)

result(
    "No NaN values in cleaned dataset",
    missing_total == 0,
)


X_numpy = X.to_numpy(
    dtype=np.float64
)

infinite_count = int(
    np.isinf(X_numpy).sum()
)

print(
    "Total infinite values:",
    infinite_count,
)

result(
    "No infinite values in cleaned dataset",
    infinite_count == 0,
)


# ==============================================================
# TRAINING SPLIT
# ==============================================================

print()
print("=" * 78)
print("CHECK 4 - RECONSTRUCT TRAINING PORTION")
print("=" * 78)

X_train = X.iloc[
    :TRAIN_ROWS
].copy()

y_train = df["Label"].iloc[
    :TRAIN_ROWS
].copy()

print()
print(
    "Training feature shape:",
    X_train.shape,
)

print(
    "Training label shape:",
    y_train.shape,
)


result(
    "Training portion has shape (80000, 260)",
    X_train.shape == (
        TRAIN_ROWS,
        EXPECTED_FEATURES,
    ),
)


# ==============================================================
# LABEL DISTRIBUTION
# ==============================================================

print()
print("-" * 78)
print("TRAINING LABEL DISTRIBUTION")
print("-" * 78)

print()

print(
    y_train.value_counts(
        dropna=False
    ).sort_index()
)

print()

print(
    "Training label transitions:",
    int(
        (y_train.values[1:] != y_train.values[:-1]).sum()
    ),
)


# ==============================================================
# LOAD SCALER
# ==============================================================

print()
print("=" * 78)
print("CHECK 5 - SAVED SCALER VS DATASET TRAINING STATISTICS")
print("=" * 78)

with open(
    SCALER_PATH,
    "rb",
) as f:

    scaler = pickle.load(f)


result(
    "Scaler is StandardScaler",
    type(scaler).__name__ == "StandardScaler",
    f"Type: {type(scaler).__name__}",
)

result(
    "Scaler expects 260 features",
    getattr(scaler, "n_features_in_", None)
    == EXPECTED_FEATURES,
)


# ==============================================================
# CALCULATE TRAINING STATISTICS
# ==============================================================

print()
print("Calculating statistics from first 80,000 rows...")

# StandardScaler uses population variance (ddof=0),
# so pandas std(ddof=0) is used here.

train_mean = X_train.mean(
    axis=0
).to_numpy(
    dtype=np.float64
)

train_std = X_train.std(
    axis=0,
    ddof=0,
).to_numpy(
    dtype=np.float64
)

saved_mean = np.asarray(
    scaler.mean_,
    dtype=np.float64,
)

saved_scale = np.asarray(
    scaler.scale_,
    dtype=np.float64,
)


# ==============================================================
# SCALER MEAN COMPARISON
# ==============================================================

mean_abs_diff = np.abs(
    train_mean
    - saved_mean
)

mean_max_diff = float(
    np.max(mean_abs_diff)
)

mean_avg_diff = float(
    np.mean(mean_abs_diff)
)


print()
print("SCALER MEAN COMPARISON")
print("-" * 78)

print(
    "Maximum absolute difference:",
    f"{mean_max_diff:.12g}",
)

print(
    "Average absolute difference:",
    f"{mean_avg_diff:.12g}",
)


mean_match = (
    mean_max_diff
    <= SCALER_TOLERANCE
)

result(
    "Saved scaler mean matches first 80,000 rows",
    mean_match,
    f"Max difference = {mean_max_diff:.12g}",
)


# ==============================================================
# SCALER STD COMPARISON
# ==============================================================

std_abs_diff = np.abs(
    train_std
    - saved_scale
)

std_max_diff = float(
    np.max(std_abs_diff)
)

std_avg_diff = float(
    np.mean(std_abs_diff)
)


print()
print("SCALER SCALE COMPARISON")
print("-" * 78)

print(
    "Maximum absolute difference:",
    f"{std_max_diff:.12g}",
)

print(
    "Average absolute difference:",
    f"{std_avg_diff:.12g}",
)


std_match = (
    std_max_diff
    <= SCALER_TOLERANCE
)

result(
    "Saved scaler scale matches first 80,000 rows",
    std_match,
    f"Max difference = {std_max_diff:.12g}",
)


# ==============================================================
# SCALER OVERALL
# ==============================================================

scaler_match = (
    mean_match
    and std_match
)

print()
print("-" * 78)

result(
    "OVERALL SCALER STATISTICS",
    scaler_match,
    (
        "Saved scaler matches the first 80,000 cleaned training rows."
        if scaler_match
        else
        "Saved scaler statistics do NOT match the first 80,000 rows."
    ),
)


# ==============================================================
# LOAD MEDIANS
# ==============================================================

print()
print("=" * 78)
print("CHECK 6 - SAVED MEDIANS VS TRAINING DATA")
print("=" * 78)

with open(
    MEDIANS_PATH,
    "rb",
) as f:

    saved_medians = pickle.load(f)


print()
print(
    "Median artifact type:",
    type(saved_medians).__name__,
)


# ==============================================================
# CALCULATE ACTUAL MEDIANS
# ==============================================================

print()
print("Calculating medians from first 80,000 rows...")

actual_medians = X_train.median(
    axis=0,
    skipna=True,
).to_numpy(
    dtype=np.float64
)


# ==============================================================
# EXTRACT SAVED MEDIANS
# ==============================================================

if isinstance(
    saved_medians,
    pd.Series
):

    saved_median_names = list(
        saved_medians.index
    )

    saved_median_values = (
        saved_medians
        .reindex(feature_names)
        .to_numpy(
            dtype=np.float64
        )
    )

elif isinstance(
    saved_medians,
    dict
):

    saved_median_names = list(
        saved_medians.keys()
    )

    saved_median_values = np.asarray(
        [
            saved_medians.get(
                feature,
                np.nan
            )
            for feature in feature_names
        ],
        dtype=np.float64,
    )

else:

    saved_median_names = None

    saved_median_values = np.asarray(
        saved_medians,
        dtype=np.float64,
    )


# ==============================================================
# MEDIAN NAME CHECK
# ==============================================================

if saved_median_names is not None:

    median_names_match = (
        set(saved_median_names)
        == set(feature_names)
    )

    result(
        "Median feature names match",
        median_names_match,
    )

else:

    median_names_match = (
        len(saved_median_values)
        == EXPECTED_FEATURES
    )

    result(
        "Median count is 260",
        median_names_match,
    )


# ==============================================================
# MEDIAN COMPARISON
# ==============================================================

valid_median_mask = (
    np.isfinite(actual_medians)
    & np.isfinite(saved_median_values)
)


if valid_median_mask.any():

    median_abs_diff = np.abs(
        actual_medians[valid_median_mask]
        - saved_median_values[valid_median_mask]
    )

    median_max_diff = float(
        np.max(median_abs_diff)
    )

    median_avg_diff = float(
        np.mean(median_abs_diff)
    )

else:

    median_max_diff = np.inf
    median_avg_diff = np.inf


print()
print("MEDIAN COMPARISON")
print("-" * 78)

print(
    "Maximum absolute difference:",
    f"{median_max_diff:.12g}",
)

print(
    "Average absolute difference:",
    f"{median_avg_diff:.12g}",
)


median_values_match = (
    median_max_diff
    <= MEDIAN_TOLERANCE
)

result(
    "Saved medians match first 80,000 rows",
    median_values_match,
    f"Max difference = {median_max_diff:.12g}",
)


# ==============================================================
# MEDIAN OVERALL
# ==============================================================

median_match = (
    median_names_match
    and median_values_match
)

print()
print("-" * 78)

result(
    "OVERALL MEDIAN STATISTICS",
    median_match,
    (
        "Saved medians match the first 80,000 cleaned training rows."
        if median_match
        else
        "Saved medians do NOT match the first 80,000 rows."
    ),
)


# ==============================================================
# ID CHECK
# ==============================================================

print()
print("=" * 78)
print("CHECK 7 - ID FEATURE")
print("=" * 78)

id_present = "Id" in feature_names

result(
    "Id is included among the 260 training features",
    id_present,
)

if id_present:

    id_index = feature_names.index(
        "Id"
    )

    print()
    print(
        "Id position:",
        id_index,
    )

    print(
        "Id training mean:",
        f"{train_mean[id_index]:.8f}",
    )

    print(
        "Id training std:",
        f"{train_std[id_index]:.8f}",
    )


# ==============================================================
# FEATURE STATISTICS SUMMARY
# ==============================================================

print()
print("=" * 78)
print("CHECK 8 - EXTREME FEATURE STATISTICS")
print("=" * 78)

print()
print(
    "Features with zero training standard deviation:",
    int(
        np.sum(
            train_std == 0
        )
    ),
)

print(
    "Features with very small std (<1e-12):",
    int(
        np.sum(
            train_std < 1e-12
        )
    ),
)

print(
    "Features with NaN training means:",
    int(
        np.isnan(train_mean).sum()
    ),
)

print(
    "Features with NaN training std:",
    int(
        np.isnan(train_std).sum()
    ),
)


# ==============================================================
# FINAL SUMMARY
# ==============================================================

print()
print()
print("=" * 78)
print("FINAL RESULT")
print("=" * 78)

print()

print(
    "1. Feature configuration :",
    "PASS"
)

print(
    "2. Scaler statistics     :",
    "PASS" if scaler_match else "FAIL"
)

print(
    "3. Median statistics     :",
    "PASS" if median_match else "FAIL"
)

print()

if scaler_match and median_match:

    print(
        "ALL STATISTICAL ARTIFACT CHECKS PASSED."
    )

    print()
    print(
        "The saved scaler and median values are consistent "
        "with the first 80,000 rows of cleaned_dataset.csv."
    )

    print()
    print(
        "The next investigation should therefore focus on "
        "the difference between Dataset 1 ordering/distribution "
        "and Dataset 3–5 ordering/distribution."
    )

else:

    print(
        "ONE OR MORE STATISTICAL ARTIFACT CHECKS FAILED."
    )

    print()
    print(
        "This is important: the saved preprocessing artifacts "
        "may not have been fitted from the same first 80,000 "
        "rows used by the LSTM training notebook."
    )

    print()
    print(
        "Do NOT replace the artifacts yet."
    )

    print(
        "Use the differences above to identify what was actually "
        "used to create the artifacts."
    )


print()
print("=" * 78)
print("AUDIT COMPLETE")
print("=" * 78)

print()
print("No project files were modified.")
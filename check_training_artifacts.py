# ==============================================================
# TRAINING ARTIFACT CONSISTENCY CHECK
# ==============================================================
#
# Purpose:
#   Check whether the deployment artifacts match the 260 features
#   actually used when training 01_lstm_best.keras.
#
# Checks:
#   1. Feature names/count/order
#   2. StandardScaler feature configuration
#   3. Training median feature configuration
#
# IMPORTANT:
#   - READ ONLY
#   - Does NOT modify any files
#   - Does NOT retrain models
#   - Does NOT modify pickle files
#   - Does NOT modify cleaned_dataset.csv
#
# Run from project root:
#
#   python check_training_artifacts.py
#
# ==============================================================

from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd


# ==============================================================
# PROJECT PATHS
# ==============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CLEANED_DATASET = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_dataset.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"

FEATURE_NAMES_PATH = (
    MODELS_DIR
    / "lstm_feature_names_260.pkl"
)

SCALER_PATH = (
    MODELS_DIR
    / "scaler_lstm_260.pkl"
)

MEDIANS_PATH = (
    MODELS_DIR
    / "train_medians_lstm_260.pkl"
)


EXPECTED_FEATURE_COUNT = 260


# ==============================================================
# RESULT TRACKING
# ==============================================================

results = []


def record(name, passed, details=""):
    results.append(
        {
            "name": name,
            "passed": passed,
            "details": details,
        }
    )


def print_result(name, passed, details=""):
    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}"
    )

    if details:
        print(
            f"       {details}"
        )


# ==============================================================
# HEADER
# ==============================================================

print()
print("=" * 75)
print("TRAINING ARTIFACT CONSISTENCY CHECK")
print("=" * 75)

print()
print("Project root:")
print(PROJECT_ROOT)

print()
print("This script is READ-ONLY.")
print("No project files will be modified.")

print()
print("=" * 75)


# ==============================================================
# CHECK FILE EXISTENCE
# ==============================================================

print()
print("CHECK 0 - REQUIRED FILES")
print("-" * 75)


required_files = {
    "cleaned_dataset.csv": CLEANED_DATASET,
    "lstm_feature_names_260.pkl": FEATURE_NAMES_PATH,
    "scaler_lstm_260.pkl": SCALER_PATH,
    "train_medians_lstm_260.pkl": MEDIANS_PATH,
}

all_files_exist = True

for name, path in required_files.items():

    exists = path.exists()

    if exists:
        print_result(
            f"{name} exists",
            True,
            str(path),
        )
    else:
        print_result(
            f"{name} exists",
            False,
            f"NOT FOUND: {path}",
        )
        all_files_exist = False

    record(
        f"{name} exists",
        exists,
        str(path),
    )


if not all_files_exist:

    print()
    print("=" * 75)
    print("CANNOT CONTINUE")
    print("=" * 75)
    print("One or more required files are missing.")
    print()
    print("Place this script in the project root and verify:")
    print("  data/processed/cleaned_dataset.csv")
    print("  models/lstm_feature_names_260.pkl")
    print("  models/scaler_lstm_260.pkl")
    print("  models/train_medians_lstm_260.pkl")
    print()

    sys.exit(1)


# ==============================================================
# LOAD CLEANED DATASET HEADER
# ==============================================================

print()
print("=" * 75)
print("CHECK 1 - FEATURE NAMES AND ORDER")
print("=" * 75)

print()
print("Reading cleaned_dataset.csv header only...")

try:

    dataset_header = pd.read_csv(
        CLEANED_DATASET,
        nrows=0,
    )

except Exception as error:

    print_result(
        "Read cleaned_dataset.csv header",
        False,
        str(error),
    )

    sys.exit(1)


dataset_columns = dataset_header.columns.tolist()

print()
print(
    f"Dataset columns found: {len(dataset_columns)}"
)


# --------------------------------------------------------------
# Label check
# --------------------------------------------------------------

label_exists = "Label" in dataset_columns

print_result(
    "Label column exists",
    label_exists,
)

record(
    "Label column exists",
    label_exists,
)


if not label_exists:

    print()
    print("ERROR: cleaned_dataset.csv does not contain Label.")
    sys.exit(1)


# --------------------------------------------------------------
# Training feature columns
# --------------------------------------------------------------

training_features = [
    column
    for column in dataset_columns
    if column != "Label"
]

print()
print(
    f"Training feature count from cleaned_dataset.csv: "
    f"{len(training_features)}"
)

feature_count_ok = (
    len(training_features)
    == EXPECTED_FEATURE_COUNT
)

print_result(
    "Training dataset contains exactly 260 features",
    feature_count_ok,
    f"Found {len(training_features)}",
)

record(
    "Training dataset contains exactly 260 features",
    feature_count_ok,
    f"Found {len(training_features)}",
)


# ==============================================================
# LOAD FEATURE ARTIFACT
# ==============================================================

print()
print("Loading:")
print(FEATURE_NAMES_PATH)

try:

    with open(
        FEATURE_NAMES_PATH,
        "rb",
    ) as file:

        deployment_features = pickle.load(file)

except Exception as error:

    print_result(
        "Load lstm_feature_names_260.pkl",
        False,
        str(error),
    )

    sys.exit(1)


# --------------------------------------------------------------
# Convert to list
# --------------------------------------------------------------

deployment_features = list(
    deployment_features
)

print()
print(
    "Deployment artifact feature count:",
    len(deployment_features),
)

artifact_count_ok = (
    len(deployment_features)
    == EXPECTED_FEATURE_COUNT
)

print_result(
    "Feature artifact contains exactly 260 features",
    artifact_count_ok,
    f"Found {len(deployment_features)}",
)

record(
    "Feature artifact contains exactly 260 features",
    artifact_count_ok,
)


# ==============================================================
# CHECK FEATURE NAMES
# ==============================================================

print()
print("-" * 75)
print("CHECKING FEATURE NAMES")
print("-" * 75)


training_set = set(training_features)
deployment_set = set(deployment_features)


missing_from_artifact = [
    feature
    for feature in training_features
    if feature not in deployment_set
]

extra_in_artifact = [
    feature
    for feature in deployment_features
    if feature not in training_set
]


names_match = (
    len(missing_from_artifact) == 0
    and len(extra_in_artifact) == 0
)


if names_match:

    print_result(
        "Feature names match",
        True,
        "All training feature names are present in deployment artifact.",
    )

else:

    print_result(
        "Feature names match",
        False,
        "Feature-name mismatch detected.",
    )

    if missing_from_artifact:

        print()
        print(
            "Missing from deployment artifact:"
        )

        for feature in missing_from_artifact[:20]:

            print(
                f"  - {feature}"
            )

        if len(missing_from_artifact) > 20:

            print(
                f"  ... and "
                f"{len(missing_from_artifact) - 20} more"
            )

    if extra_in_artifact:

        print()
        print(
            "Extra features in deployment artifact:"
        )

        for feature in extra_in_artifact[:20]:

            print(
                f"  - {feature}"
            )

        if len(extra_in_artifact) > 20:

            print(
                f"  ... and "
                f"{len(extra_in_artifact) - 20} more"
            )


record(
    "Feature names match",
    names_match,
)


# ==============================================================
# CHECK FEATURE ORDER
# ==============================================================

print()
print("-" * 75)
print("CHECKING FEATURE ORDER")
print("-" * 75)


order_match = (
    training_features
    == deployment_features
)


if order_match:

    print_result(
        "Feature order matches",
        True,
        "Deployment feature order is identical to training order.",
    )

else:

    print_result(
        "Feature order matches",
        False,
        "Feature names may match, but their order is different.",
    )

    print()
    print("First ordering differences:")

    differences_found = 0

    max_check = min(
        len(training_features),
        len(deployment_features),
    )

    for index in range(max_check):

        if (
            training_features[index]
            != deployment_features[index]
        ):

            print(
                f"  Position {index}:"
            )

            print(
                f"    Training   : "
                f"{training_features[index]}"
            )

            print(
                f"    Deployment : "
                f"{deployment_features[index]}"
            )

            differences_found += 1

            if differences_found >= 20:
                break


record(
    "Feature order matches",
    order_match,
)


# ==============================================================
# CHECK 1 SUMMARY
# ==============================================================

feature_configuration_ok = (
    feature_count_ok
    and artifact_count_ok
    and names_match
    and order_match
)

print()
print("=" * 75)

print_result(
    "OVERALL FEATURE CONFIGURATION",
    feature_configuration_ok,
    "Training and deployment use the same 260 features in the same order."
    if feature_configuration_ok
    else "Feature configuration mismatch detected.",
)

record(
    "OVERALL FEATURE CONFIGURATION",
    feature_configuration_ok,
)


# ==============================================================
# LOAD SCALER
# ==============================================================

print()
print("=" * 75)
print("CHECK 2 - STANDARD SCALER")
print("=" * 75)

print()
print("Loading:")
print(SCALER_PATH)

try:

    with open(
        SCALER_PATH,
        "rb",
    ) as file:

        scaler = pickle.load(file)

except Exception as error:

    print_result(
        "Load scaler",
        False,
        str(error),
    )

    sys.exit(1)


# --------------------------------------------------------------
# Scaler type
# --------------------------------------------------------------

print()
print(
    "Scaler type:",
    type(scaler).__name__,
)


# --------------------------------------------------------------
# Scaler feature count
# --------------------------------------------------------------

scaler_has_feature_count = hasattr(
    scaler,
    "n_features_in_",
)

print_result(
    "Scaler has n_features_in_",
    scaler_has_feature_count,
)

record(
    "Scaler has n_features_in_",
    scaler_has_feature_count,
)


if scaler_has_feature_count:

    scaler_feature_count = int(
        scaler.n_features_in_
    )

    print()
    print(
        "Scaler n_features_in_:",
        scaler_feature_count,
    )

    scaler_count_ok = (
        scaler_feature_count
        == EXPECTED_FEATURE_COUNT
    )

    print_result(
        "Scaler expects exactly 260 features",
        scaler_count_ok,
        f"Found {scaler_feature_count}",
    )

    record(
        "Scaler expects exactly 260 features",
        scaler_count_ok,
    )

else:

    scaler_count_ok = False

    record(
        "Scaler expects exactly 260 features",
        False,
    )


# --------------------------------------------------------------
# Scaler mean/scale dimensions
# --------------------------------------------------------------

scaler_arrays_ok = True

if hasattr(scaler, "mean_"):

    scaler_mean_length = len(
        scaler.mean_
    )

    mean_ok = (
        scaler_mean_length
        == EXPECTED_FEATURE_COUNT
    )

    print_result(
        "Scaler mean_ has 260 values",
        mean_ok,
        f"Found {scaler_mean_length}",
    )

    record(
        "Scaler mean_ has 260 values",
        mean_ok,
    )

    scaler_arrays_ok &= mean_ok

else:

    print_result(
        "Scaler contains mean_",
        False,
    )

    record(
        "Scaler contains mean_",
        False,
    )

    scaler_arrays_ok = False


if hasattr(scaler, "scale_"):

    scaler_scale_length = len(
        scaler.scale_
    )

    scale_ok = (
        scaler_scale_length
        == EXPECTED_FEATURE_COUNT
    )

    print_result(
        "Scaler scale_ has 260 values",
        scale_ok,
        f"Found {scaler_scale_length}",
    )

    record(
        "Scaler scale_ has 260 values",
        scale_ok,
    )

    scaler_arrays_ok &= scale_ok

else:

    print_result(
        "Scaler contains scale_",
        False,
    )

    record(
        "Scaler contains scale_",
        False,
    )

    scaler_arrays_ok = False


# --------------------------------------------------------------
# Scaler finite values
# --------------------------------------------------------------

scaler_values_ok = True

if hasattr(scaler, "mean_"):

    mean_finite = np.isfinite(
        np.asarray(scaler.mean_)
    ).all()

    print_result(
        "Scaler mean_ contains only finite values",
        mean_finite,
    )

    record(
        "Scaler mean_ contains only finite values",
        mean_finite,
    )

    scaler_values_ok &= mean_finite


if hasattr(scaler, "scale_"):

    scale_finite = np.isfinite(
        np.asarray(scaler.scale_)
    ).all()

    print_result(
        "Scaler scale_ contains only finite values",
        scale_finite,
    )

    record(
        "Scaler scale_ contains only finite values",
        scale_finite,
    )

    scaler_values_ok &= scale_finite


scaler_overall_ok = (
    scaler_has_feature_count
    and scaler_count_ok
    and scaler_arrays_ok
    and scaler_values_ok
)

print()
print_result(
    "OVERALL SCALER CONFIGURATION",
    scaler_overall_ok,
    "Scaler is configured for the expected 260 features."
    if scaler_overall_ok
    else "Scaler configuration problem detected.",
)

record(
    "OVERALL SCALER CONFIGURATION",
    scaler_overall_ok,
)


# ==============================================================
# LOAD TRAINING MEDIANS
# ==============================================================

print()
print("=" * 75)
print("CHECK 3 - TRAINING MEDIANS")
print("=" * 75)

print()
print("Loading:")
print(MEDIANS_PATH)

try:

    with open(
        MEDIANS_PATH,
        "rb",
    ) as file:

        train_medians = pickle.load(file)

except Exception as error:

    print_result(
        "Load training medians",
        False,
        str(error),
    )

    sys.exit(1)


# ==============================================================
# MEDIAN STRUCTURE
# ==============================================================

print()
print(
    "Median artifact type:",
    type(train_medians).__name__,
)


# --------------------------------------------------------------
# Convert/check median representation
# --------------------------------------------------------------

median_keys = None
median_values = None

if isinstance(
    train_medians,
    pd.Series
):

    median_keys = list(
        train_medians.index
    )

    median_values = train_medians.to_numpy()

elif isinstance(
    train_medians,
    dict
):

    median_keys = list(
        train_medians.keys()
    )

    median_values = np.asarray(
        list(train_medians.values()),
        dtype=np.float64,
    )

elif isinstance(
    train_medians,
    (list, tuple, np.ndarray)
):

    median_values = np.asarray(
        train_medians
    )

else:

    print_result(
        "Recognized median artifact structure",
        False,
        f"Unsupported type: {type(train_medians).__name__}",
    )

    record(
        "Recognized median artifact structure",
        False,
    )

    median_values = None


# --------------------------------------------------------------
# Median count
# --------------------------------------------------------------

if median_values is not None:

    print()
    print(
        "Median count:",
        len(median_values),
    )

    median_count_ok = (
        len(median_values)
        == EXPECTED_FEATURE_COUNT
    )

    print_result(
        "Training medians contain exactly 260 values",
        median_count_ok,
        f"Found {len(median_values)}",
    )

    record(
        "Training medians contain exactly 260 values",
        median_count_ok,
    )

else:

    median_count_ok = False

    record(
        "Training medians contain exactly 260 values",
        False,
    )


# ==============================================================
# MEDIAN FEATURE NAME CHECK
# ==============================================================

median_feature_names_ok = True


if median_keys is not None:

    print()
    print(
        "Median artifact contains feature names."
    )

    median_set = set(
        median_keys
    )

    missing_median_features = [
        feature
        for feature in training_features
        if feature not in median_set
    ]

    extra_median_features = [
        feature
        for feature in median_keys
        if feature not in set(training_features)
    ]

    if (
        not missing_median_features
        and not extra_median_features
    ):

        print_result(
            "Median feature names match training features",
            True,
        )

    else:

        print_result(
            "Median feature names match training features",
            False,
        )

        if missing_median_features:

            print(
                "Missing median features:"
            )

            for feature in missing_median_features[:20]:
                print(
                    f"  - {feature}"
                )

        if extra_median_features:

            print(
                "Extra median features:"
            )

            for feature in extra_median_features[:20]:
                print(
                    f"  - {feature}"
                )

        median_feature_names_ok = False

    record(
        "Median feature names match training features",
        median_feature_names_ok,
    )

else:

    # A list/array of medians has no feature names.
    # Count can still be verified, but exact name mapping
    # cannot be verified from this artifact alone.

    print_result(
        "Median feature names match training features",
        None if False else False,
        "Median artifact contains values without feature names; exact feature-to-median mapping cannot be verified from this file alone.",
    )

    record(
        "Median feature names match training features",
        False,
        "No feature names stored in median artifact.",
    )

    median_feature_names_ok = False


# --------------------------------------------------------------
# Median finite values
# --------------------------------------------------------------

median_values_ok = False

if median_values is not None:

    try:

        median_values_numeric = np.asarray(
            median_values,
            dtype=np.float64,
        )

        median_values_ok = np.isfinite(
            median_values_numeric
        ).all()

    except Exception:

        median_values_ok = False

    print_result(
        "Training medians contain only finite values",
        median_values_ok,
    )

    record(
        "Training medians contain only finite values",
        median_values_ok,
    )


# --------------------------------------------------------------
# Overall median configuration
# --------------------------------------------------------------

median_overall_ok = (
    median_count_ok
    and median_values_ok
    and median_feature_names_ok
)

print()
print_result(
    "OVERALL MEDIAN CONFIGURATION",
    median_overall_ok,
    "Median artifact contains 260 finite values with matching feature names."
    if median_overall_ok
    else "Median configuration cannot be fully verified.",
)

record(
    "OVERALL MEDIAN CONFIGURATION",
    median_overall_ok,
)


# ==============================================================
# FINAL SUMMARY
# ==============================================================

print()
print()
print("=" * 75)
print("FINAL PASS / FAIL SUMMARY")
print("=" * 75)

for result in results:

    status = (
        "PASS"
        if result["passed"]
        else "FAIL"
    )

    print(
        f"[{status}] {result['name']}"
    )


# --------------------------------------------------------------
# Main conclusions
# --------------------------------------------------------------

print()
print("=" * 75)
print("MAIN CONCLUSIONS")
print("=" * 75)


feature_final = feature_configuration_ok
scaler_final = scaler_overall_ok
median_final = median_overall_ok


print()
print(
    f"1. Feature names/count/order : "
    f"{'PASS' if feature_final else 'FAIL'}"
)

print(
    f"2. StandardScaler            : "
    f"{'PASS' if scaler_final else 'FAIL'}"
)

print(
    f"3. Training medians          : "
    f"{'PASS' if median_final else 'FAIL'}"
)


# --------------------------------------------------------------
# Important interpretation
# --------------------------------------------------------------

print()
print("=" * 75)
print("INTERPRETATION")
print("=" * 75)

if (
    feature_final
    and scaler_final
    and median_final
):

    print(
        "ALL THREE CHECKS PASSED."
    )

    print()
    print(
        "The deployment feature artifact, scaler, and "
        "training-median artifact are structurally consistent "
        "with the 260 features in cleaned_dataset.csv."
    )

    print()
    print(
        "This does NOT by itself prove that the median values "
        "or scaler statistics were originally fitted from the "
        "same exact Dataset-1 training rows."
    )

    print()
    print(
        "It DOES establish that their feature configuration "
        "is consistent."
    )

else:

    print(
        "ONE OR MORE CHECKS FAILED."
    )

    print()
    print(
        "Do NOT modify or retrain the models yet."
    )

    print(
        "First inspect the specific FAIL items above."
    )


# ==============================================================
# EXTRA INFORMATION
# ==============================================================

print()
print("=" * 75)
print("TRAINING DATA FEATURE PREVIEW")
print("=" * 75)

print()
print("First 10 training features:")

for index, feature in enumerate(
    training_features[:10]
):

    print(
        f"  {index:03d}: {feature}"
    )


print()
print("Last 10 training features:")

start_index = max(
    0,
    len(training_features) - 10
)

for index in range(
    start_index,
    len(training_features)
):

    print(
        f"  {index:03d}: "
        f"{training_features[index]}"
    )


print()
print("=" * 75)
print("CHECK COMPLETED")
print("=" * 75)

print()
print(
    "No files were modified."
)
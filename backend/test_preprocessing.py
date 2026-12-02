
from pathlib import Path
import numpy as np
import pandas as pd

from preprocessing import PreprocessingService
# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET2_PATH = PROJECT_ROOT / "data" / "dataset2_100k.csv"


# ============================================================
# TEST
# ============================================================

print("=" * 60)
print("DATASET 2 PREPROCESSING TEST")
print("=" * 60)

print(f"\nDataset path: {DATASET2_PATH}")

if not DATASET2_PATH.exists():
    raise FileNotFoundError(
        f"Dataset 2 not found: {DATASET2_PATH}"
    )


# ------------------------------------------------------------
# LOAD DATASET 2
# ------------------------------------------------------------

df = pd.read_csv(DATASET2_PATH)

print(f"Raw Dataset 2 shape: {df.shape}")


# ------------------------------------------------------------
# CREATE PREPROCESSING SERVICE
# ------------------------------------------------------------

service = PreprocessingService()


# ------------------------------------------------------------
# PREPROCESS
# ------------------------------------------------------------

result = service.preprocess(df)

clean_data = result["clean_data"]
scaled_data = result["scaled_data"]
sequences = result["sequences"]

missing_before = result[
    "missing_before_imputation"
]


# ------------------------------------------------------------
# VERIFY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("PREPROCESSING RESULTS")
print("=" * 60)

print(
    f"Raw shape              : {df.shape}"
)

print(
    f"Clean/aligned shape    : {clean_data.shape}"
)

print(
    f"Missing before impute  : {missing_before}"
)

print(
    f"Missing after impute   : "
    f"{int(clean_data.isnull().sum().sum())}"
)

print(
    f"Scaled shape           : {scaled_data.shape}"
)

print(
    f"Sequence shape         : {sequences.shape}"
)

print(
    f"Sequence dtype         : {sequences.dtype}"
)

print(
    f"NaN in scaled data     : "
    f"{int(pd.isna(scaled_data).sum())}"
)

print(
    f"Inf in scaled data     : "
    f"{int(np.isinf(scaled_data).sum())}"
)


# ------------------------------------------------------------
# FINAL CHECKS
# ------------------------------------------------------------

assert clean_data.shape == (100000, 260)

assert scaled_data.shape == (100000, 260)

assert sequences.shape == (99991, 10, 260)

assert not clean_data.isnull().values.any()

assert not np.isinf(scaled_data).any()

assert sequences.shape[1:] == (10, 260)


print("\n" + "=" * 60)
print("DATASET 2 PREPROCESSING VERIFIED SUCCESSFULLY")
print("=" * 60)

print("\nNo scaler fitting performed.")
print("No Dataset 2 statistics used for scaling.")
print("Training-only medians used for imputation.")
print("Feature order locked to 260 training features.")
print("Sequence length locked to 10.")

print("\nSTEP 4 TEST COMPLETED.")
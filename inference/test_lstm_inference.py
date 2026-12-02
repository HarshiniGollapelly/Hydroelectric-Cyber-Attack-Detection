from pathlib import Path
import sys
import pandas as pd

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT")
sys.path.insert(0, str(PROJECT_ROOT))

# Import the deployment inference module
from inference.lstm_inference import predict_window


# ============================================================
# DATASET 2
# ============================================================

DATASET2 = PROJECT_ROOT / "data" / "dataset2_100k.csv"

print("=" * 70)
print("DATASET 2 INFERENCE TEST")
print("=" * 70)

print(f"Dataset: {DATASET2}")

# Load Dataset 2
df = pd.read_csv(DATASET2)

print(f"Dataset 2 shape: {df.shape}")


# ============================================================
# SELECT EXACTLY 10 CONSECUTIVE ROWS
# ============================================================

test_window = df.iloc[:10].copy()

print()
print(f"Testing rows: {len(test_window)}")


# Show true labels if available
if "Label" in test_window.columns:
    true_labels = test_window["Label"].tolist()
    print(f"True labels: {true_labels}")


# ============================================================
# RUN INFERENCE
# ============================================================

print()
print("Running inference...")
print()

result = predict_window(test_window)


# ============================================================
# PRIMARY MODEL RESULT
# ============================================================

print("=" * 70)
print("INFERENCE RESULT")
print("=" * 70)

print(f"Primary model       : {result['primary_model']}")
print(f"Primary probability : {result['primary_probability']:.6f}")
print(f"Primary prediction  : {result['primary_prediction']}")
print(f"Primary class       : {result['primary_class']}")


# ============================================================
# ALL FOUR LSTM MODELS
# ============================================================

print()
print("-" * 70)
print("ALL FOUR MODELS")
print("-" * 70)

for model_name, model_result in result["models"].items():

    print(f"\n{model_name}")

    print(
        f"  Probability : "
        f"{model_result['probability']:.6f}"
    )

    print(
        f"  Prediction  : "
        f"{model_result['prediction']}"
    )

    print(
        f"  Class       : "
        f"{model_result['class']}"
    )


# ============================================================
# COMPLETION
# ============================================================

print()
print("=" * 70)
print("TEST COMPLETED")
print("=" * 70)

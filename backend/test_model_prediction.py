from pathlib import Path
import numpy as np
import pandas as pd

from preprocessing import PreprocessingService
from model_service import ModelService


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET2_PATH = PROJECT_ROOT / "data" / "dataset2_100k.csv"


# ============================================================
# CONFIGURATION
# ============================================================

THRESHOLD = 0.50


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("STEP 5 - FOUR LSTM MODEL PREDICTION TEST")
print("=" * 70)


# ============================================================
# LOAD DATASET 2
# ============================================================

if not DATASET2_PATH.exists():
    raise FileNotFoundError(
        f"Dataset 2 not found: {DATASET2_PATH}"
    )

print(f"\nDataset: {DATASET2_PATH}")

df = pd.read_csv(DATASET2_PATH)

print(f"Raw Dataset 2 shape: {df.shape}")


# ============================================================
# PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("RUNNING PREPROCESSING")
print("=" * 70)

preprocessing_service = PreprocessingService()

preprocessed = preprocessing_service.preprocess(df)

sequences = preprocessed["sequences"]

print(f"\nModel input shape: {sequences.shape}")


# ============================================================
# VALIDATE MODEL INPUT
# ============================================================

assert sequences.ndim == 3
assert sequences.shape[1] == 10
assert sequences.shape[2] == 260
assert sequences.dtype == np.float32
assert np.isfinite(sequences).all()

print("Input validation: PASSED")
print("Expected shape: (*, 10, 260)")
print("Actual shape  :", sequences.shape)


# ============================================================
# LOAD MODEL SERVICE
# ============================================================

print("\n" + "=" * 70)
print("LOADING FOUR TRAINED MODELS")
print("=" * 70)

model_service = ModelService()


# ============================================================
# RUN PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("RUNNING FOUR-MODEL INFERENCE")
print("=" * 70)

results = model_service.predict(sequences)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FOUR-MODEL PREDICTION RESULTS")
print("=" * 70)

for model_name, result in results.items():

    probabilities = result["probabilities"]
    predictions = result["predictions"]

    normal_count = int(
        np.sum(predictions == 0)
    )

    attack_count = int(
        np.sum(predictions == 1)
    )

    print(f"\n{model_name}")

    print(
        f"  Probability range : "
        f"{probabilities.min():.6f} - "
        f"{probabilities.max():.6f}"
    )

    print(
        f"  Mean probability  : "
        f"{probabilities.mean():.6f}"
    )

    print(
        f"  Normal predictions: {normal_count}"
    )

    print(
        f"  Attack predictions: {attack_count}"
    )

    print(
        f"  Total predictions : "
        f"{len(predictions)}"
    )


# ============================================================
# LATEST OBSERVATION
# ============================================================

print("\n" + "=" * 70)
print("LATEST OBSERVATION RESULT")
print("=" * 70)

for model_name, result in results.items():

    probability = float(
        result["probabilities"][-1]
    )

    prediction = int(
        result["predictions"][-1]
    )

    classification = (
        "Attack"
        if prediction == 1
        else "Normal"
    )

    print(f"\n{model_name}")
    print(f"  Probability : {probability:.6f}")
    print(f"  Threshold   : {THRESHOLD:.2f}")
    print(f"  Prediction  : {prediction}")
    print(f"  Class       : {classification}")


# ============================================================
# SAVE PREDICTIONS
# ============================================================

output_dir = PROJECT_ROOT / "output"
output_dir.mkdir(exist_ok=True)

prediction_rows = []

for model_name, result in results.items():

    probabilities = result["probabilities"]
    predictions = result["predictions"]

    for i in range(len(predictions)):

        prediction_rows.append({
            "sequence_index": i,
            "model": model_name,
            "probability": float(
                probabilities[i]
            ),
            "prediction": int(
                predictions[i]
            ),
            "classification": (
                "Attack"
                if predictions[i] == 1
                else "Normal"
            ),
        })


predictions_df = pd.DataFrame(
    prediction_rows
)

output_path = (
    output_dir /
    "backend_four_model_predictions.csv"
)

predictions_df.to_csv(
    output_path,
    index=False
)


# ============================================================
# FINAL VALIDATION
# ============================================================

assert len(results) == 4

for model_name, result in results.items():

    assert len(
        result["probabilities"]
    ) == len(sequences)

    assert len(
        result["predictions"]
    ) == len(sequences)

    assert np.isfinite(
        result["probabilities"]
    ).all()

    assert set(
        np.unique(result["predictions"])
    ).issubset({0, 1})


# ============================================================
# SUCCESS
# ============================================================

print("\n" + "=" * 70)
print("STEP 5 VERIFIED SUCCESSFULLY")
print("=" * 70)

print(
    "\nAll four trained LSTM models successfully received "
    "the preprocessed Dataset 2 sequences."
)

print(
    "No model training performed."
)

print(
    "No scaler fitting performed."
)

print(
    "No Dataset 2 statistics used for scaling."
)

print(
    f"Predictions saved to: {output_path}"
)

print("\n" + "=" * 70)
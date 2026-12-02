# ============================================================
# TOPSIS-INTEGRATED LSTM INFERENCE
# AI-Based Critical Infrastructure Cybersecurity Assistant
# ============================================================

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT")

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 10
THRESHOLD = 0.50

MODEL_PATHS = {
    "LSTM Baseline":
        MODELS_DIR / "01_lstm_best.keras",

    "LSTM + EO":
        MODELS_DIR / "02_lstm_eo_best.keras",

    "LSTM + GRU":
        MODELS_DIR / "05_lstm_gru_best.keras",

    "LSTM + GRU + EO":
        MODELS_DIR / "06_lstm_gru_eo_best.keras",
}


# ============================================================
# 3. DEPLOYMENT ARTIFACTS
# ============================================================

FEATURE_NAMES_PATH = (
    MODELS_DIR / "lstm_feature_names_260.pkl"
)

SCALER_PATH = (
    MODELS_DIR / "scaler_lstm_260.pkl"
)

MEDIANS_PATH = (
    MODELS_DIR / "train_medians_lstm_260.pkl"
)


# ============================================================
# 4. FIXED CATEGORICAL MAPPINGS
# ============================================================

CATEGORY_MAPPINGS = {

    "common[0].Md": {
        "DER Simulator": 1,
        "DER Simulator 100 kW": 0,
    },

    "common[0].Opt": {
        "10 kW DER": 0,
        "1.2.3.1": 1,
    },

    "common[0].Vr": {
        "1.2.3": 0,
        "1.0.0": 1,
    },

    "common[0].SN": {
        "SN-Three-Phase": 0,
        "1100058974": 1,
        "1100058974.0": 1,
    },
}


TRAINING_MODES = {
    "common[0].Md": 1,
    "common[0].Opt": 0,
    "common[0].Vr": 0,
    "common[0].SN": 0,
}


# ============================================================
# 5. LOAD DEPLOYMENT ARTIFACTS
# ============================================================

print("=" * 70)
print("LOADING DEPLOYMENT ARTIFACTS")
print("=" * 70)

with open(FEATURE_NAMES_PATH, "rb") as f:
    FEATURE_NAMES = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    SCALER = pickle.load(f)

with open(MEDIANS_PATH, "rb") as f:
    TRAIN_MEDIANS = pickle.load(f)

print("Feature count:", len(FEATURE_NAMES))
print("Expected input:", (SEQUENCE_LENGTH, len(FEATURE_NAMES)))


# ============================================================
# 6. LOAD FOUR LSTM MODELS
# ============================================================

print("\n" + "=" * 70)
print("LOADING FOUR LSTM MODELS")
print("=" * 70)

MODELS = {}

for model_name, model_path in MODEL_PATHS.items():

    print(f"Loading: {model_name}")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    MODELS[model_name] = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    print(
        f"  Input : {MODELS[model_name].input_shape}"
    )

    print(
        f"  Output: {MODELS[model_name].output_shape}"
    )

print("\nAll four models loaded successfully.")


# ============================================================
# 7. PREPROCESS DATASET 2
# ============================================================

def preprocess_dataset2(df):
    """
    Apply the exact deployment preprocessing pipeline.

    Important:
    - Uses locked 260 training features.
    - Keeps Id.
    - Uses fixed categorical mappings.
    - Uses Dataset-1 training medians only.
    - Uses Dataset-1 training scaler only.
    """

    df = df.copy()

    # --------------------------------------------------------
    # Remove Label from model input if present
    # --------------------------------------------------------

    if "Label" in df.columns:
        df = df.drop(columns=["Label"])

    # --------------------------------------------------------
    # Feature alignment
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "Dataset is missing required features:\n"
            + "\n".join(missing_features)
        )

    # Exact locked order
    X = df[FEATURE_NAMES].copy()

    # --------------------------------------------------------
    # Fixed categorical mapping
    # --------------------------------------------------------

    for column, mapping in CATEGORY_MAPPINGS.items():

        if column not in X.columns:
            continue

        X[column] = X[column].map(mapping)

        # Missing/unknown category → Dataset-1 training mode
        X[column] = X[column].fillna(
            TRAINING_MODES[column]
        )

    # --------------------------------------------------------
    # Convert everything to numeric
    # --------------------------------------------------------

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # --------------------------------------------------------
    # Replace infinities
    # --------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Training-only median imputation
    # --------------------------------------------------------

    X = X.fillna(TRAIN_MEDIANS)

    # Final safety check
    if X.isnull().sum().sum() != 0:
        raise ValueError(
            "NaN values remain after training-median imputation."
        )

    # --------------------------------------------------------
    # Dataset-1 training scaler
    # --------------------------------------------------------

    X_scaled = SCALER.transform(X)

    X_scaled = X_scaled.astype(
        np.float32
    )

    return X_scaled


# ============================================================
# 8. CREATE 10-TIMESTEP SEQUENCES
# ============================================================

def create_sequences(X):

    sequences = []

    for i in range(
        SEQUENCE_LENGTH - 1,
        len(X)
    ):

        sequence = X[
            i - SEQUENCE_LENGTH + 1:
            i + 1
        ]

        sequences.append(sequence)

    return np.asarray(
        sequences,
        dtype=np.float32
    )


# ============================================================
# 9. PREDICT USING ALL FOUR MODELS
# ============================================================

def predict_all_models(X_sequences):

    predictions = {}

    for model_name, model in MODELS.items():

        probabilities = model.predict(
            X_sequences,
            verbose=0
        ).reshape(-1)

        classes = (
            probabilities >= THRESHOLD
        ).astype(int)

        predictions[model_name] = {
            "probability": probabilities,
            "prediction": classes,
        }

    return predictions


# ============================================================
# 10. TOPSIS CALCULATION
# ============================================================

METRIC_NAMES = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Specificity",
    "MCC",
    "ROC-AUC",
]


def calculate_topsis(metrics_df):

    matrix = metrics_df[
        METRIC_NAMES
    ].astype(float).values

    # --------------------------------------------------------
    # Vector normalization
    # --------------------------------------------------------

    denominator = np.sqrt(
        np.sum(matrix ** 2, axis=0)
    )

    normalized = np.zeros_like(matrix)

    for j in range(matrix.shape[1]):

        if denominator[j] == 0:

            print(
                f"WARNING: Zero denominator for "
                f"{METRIC_NAMES[j]}"
            )

            normalized[:, j] = 0

        else:

            normalized[:, j] = (
                matrix[:, j] /
                denominator[j]
            )

    # --------------------------------------------------------
    # Equal weights
    # --------------------------------------------------------

    weights = np.ones(
        len(METRIC_NAMES)
    ) / len(METRIC_NAMES)

    weighted = normalized * weights

    # --------------------------------------------------------
    # Ideal best and worst
    # --------------------------------------------------------

    ideal_best = np.max(
        weighted,
        axis=0
    )

    ideal_worst = np.min(
        weighted,
        axis=0
    )

    # --------------------------------------------------------
    # Distances
    # --------------------------------------------------------

    distance_best = np.sqrt(
        np.sum(
            (weighted - ideal_best) ** 2,
            axis=1
        )
    )

    distance_worst = np.sqrt(
        np.sum(
            (weighted - ideal_worst) ** 2,
            axis=1
        )
    )

    denominator_score = (
        distance_best +
        distance_worst
    )

    scores = np.zeros(
        len(metrics_df)
    )

    valid = denominator_score != 0

    scores[valid] = (
        distance_worst[valid] /
        denominator_score[valid]
    )

    result = metrics_df.copy()

    result["TOPSIS Score"] = scores

    result = result.sort_values(
        "TOPSIS Score",
        ascending=False
    ).reset_index(drop=True)

    result["Rank"] = (
        np.arange(len(result)) + 1
    )

    return result


# ============================================================
# 11. SELECT CURRENT MODEL
# ============================================================

def select_model_from_topsis(metrics_df):

    ranking = calculate_topsis(
        metrics_df
    )

    selected_model = ranking.iloc[0][
        "Model"
    ]

    selected_score = ranking.iloc[0][
        "TOPSIS Score"
    ]

    return (
        selected_model,
        float(selected_score),
        ranking
    )


# ============================================================
# 12. MAIN DEPLOYMENT INFERENCE
# ============================================================

def run_inference(
    dataset_path,
    selected_model=None
):

    print("\n" + "=" * 70)
    print("TOPSIS-INTEGRATED INFERENCE")
    print("=" * 70)

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = pd.read_csv(
        dataset_path
    )

    print(
        "Dataset shape:",
        df.shape
    )

    # --------------------------------------------------------
    # Save labels if available
    # --------------------------------------------------------

    true_labels = None

    if "Label" in df.columns:

        true_labels = df[
            "Label"
        ].astype(int).values

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    X_scaled = preprocess_dataset2(
        df
    )

    print(
        "Scaled shape:",
        X_scaled.shape
    )

    # --------------------------------------------------------
    # Sequence construction
    # --------------------------------------------------------

    X_sequences = create_sequences(
        X_scaled
    )

    print(
        "Sequence shape:",
        X_sequences.shape
    )

    # --------------------------------------------------------
    # Four-model prediction
    # --------------------------------------------------------

    predictions = predict_all_models(
        X_sequences
    )

    # --------------------------------------------------------
    # Display latest prediction
    # --------------------------------------------------------

    latest_results = []

    for model_name in MODEL_PATHS:

        probability = predictions[
            model_name
        ]["probability"][-1]

        prediction = predictions[
            model_name
        ]["prediction"][-1]

        latest_results.append({
            "Model": model_name,
            "Probability": probability,
            "Prediction": prediction,
            "Class": (
                "Attack"
                if prediction == 1
                else "Normal"
            ),
        })

    latest_df = pd.DataFrame(
        latest_results
    )

    print("\n" + "=" * 70)
    print("LATEST FOUR-MODEL PREDICTIONS")
    print("=" * 70)

    print(
        latest_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Selected model
    # --------------------------------------------------------

    if selected_model is None:

        selected_model = "LSTM + EO"

        print(
            "\nNo TOPSIS selection supplied."
        )

        print(
            "Using current TOPSIS-selected "
            "model from historical evaluation:"
        )

        print(
            "  ",
            selected_model
        )

    if selected_model not in MODELS:

        raise ValueError(
            f"Invalid selected model: "
            f"{selected_model}"
        )

    selected_probability = predictions[
        selected_model
    ]["probability"][-1]

    selected_prediction = predictions[
        selected_model
    ]["prediction"][-1]

    print("\n" + "=" * 70)
    print("SELECTED MODEL RESULT")
    print("=" * 70)

    print(
        "Selected model:",
        selected_model
    )

    print(
        "Probability:",
        f"{selected_probability:.6f}"
    )

    print(
        "Prediction:",
        selected_prediction
    )

    print(
        "Class:",
        "Attack"
        if selected_prediction == 1
        else "Normal"
    )

    return {
        "selected_model": selected_model,
        "selected_probability":
            float(selected_probability),
        "selected_prediction":
            int(selected_prediction),
        "selected_class":
            (
                "Attack"
                if selected_prediction == 1
                else "Normal"
            ),
        "all_model_predictions":
            predictions,
        "latest_results":
            latest_df,
        "sequences":
            X_sequences,
        "true_labels":
            true_labels,
    }


# ============================================================
# 13. TEST
# ============================================================

if __name__ == "__main__":

    dataset = (
        DATA_DIR /
        "dataset2_100k.csv"
    )

    result = run_inference(
        dataset,
        selected_model="LSTM + EO"
    )

    print("\n" + "=" * 70)
    print("TOPSIS INTEGRATED INFERENCE TEST COMPLETED")
    print("=" * 70)
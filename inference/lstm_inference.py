# ============================================================
# LSTM INFERENCE MODULE
# ============================================================
# Purpose:
#   Run inference using the FOUR already-trained LSTM models.
#
# IMPORTANT:
#   - NO model training
#   - NO retraining
#   - NO scaler fitting
#   - NO Dataset-2 statistics
#   - Uses exactly 260 features
#   - Uses sequence length = 10
#   - Uses the saved Dataset-1 training scaler
#   - Uses Dataset-1 training medians
# ============================================================

from pathlib import Path
from collections import deque
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT")
MODELS_DIR = PROJECT_ROOT / "models"


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 10
NUM_FEATURES = 260
THRESHOLD = 0.50


# ============================================================
# MODEL FILES
# ============================================================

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
# PREPROCESSING ARTIFACTS
# ============================================================

FEATURE_FILE = MODELS_DIR / "lstm_feature_names_260.pkl"
SCALER_FILE = MODELS_DIR / "scaler_lstm_260.pkl"
MEDIANS_FILE = MODELS_DIR / "train_medians_lstm_260.pkl"


# ============================================================
# FIXED CATEGORICAL MAPPINGS
# ============================================================
# These mappings were established from Dataset 1 training
# representation and Dataset 2 values.
#
# DO NOT dynamically one-hot encode frontend input.
# ============================================================

CATEGORICAL_MAPPINGS = {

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


# Training modes for missing categorical values.

CATEGORICAL_MODES = {
    "common[0].Md": 1,
    "common[0].Opt": 0,
    "common[0].Vr": 0,
    "common[0].SN": 0,
}


# ============================================================
# LOAD ARTIFACTS
# ============================================================

print("=" * 70)
print("LOADING LSTM INFERENCE ARTIFACTS")
print("=" * 70)


# ---------- Feature names ----------

if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        f"Feature artifact not found:\n{FEATURE_FILE}"
    )

with open(FEATURE_FILE, "rb") as f:
    FEATURE_NAMES = pickle.load(f)


if len(FEATURE_NAMES) != NUM_FEATURES:
    raise ValueError(
        f"Expected {NUM_FEATURES} features, "
        f"but artifact contains {len(FEATURE_NAMES)}."
    )


# ---------- Scaler ----------

if not SCALER_FILE.exists():
    raise FileNotFoundError(
        f"Scaler not found:\n{SCALER_FILE}"
    )

with open(SCALER_FILE, "rb") as f:
    SCALER = pickle.load(f)


if getattr(SCALER, "n_features_in_", None) != NUM_FEATURES:
    raise ValueError(
        "Scaler feature count does not match 260."
    )


# ---------- Training medians ----------

if not MEDIANS_FILE.exists():
    raise FileNotFoundError(
        f"Training medians not found:\n{MEDIANS_FILE}"
    )

with open(MEDIANS_FILE, "rb") as f:
    TRAIN_MEDIANS = pickle.load(f)


if len(TRAIN_MEDIANS) != NUM_FEATURES:
    raise ValueError(
        f"Expected {NUM_FEATURES} training medians, "
        f"but found {len(TRAIN_MEDIANS)}."
    )


# ============================================================
# LOAD FOUR SAVED MODELS
# ============================================================

MODELS = {}

for model_name, model_path in MODEL_PATHS.items():

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found:\n{model_path}"
        )

    print(f"Loading: {model_name}")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Verify expected input shape.

    expected_shape = (None, SEQUENCE_LENGTH, NUM_FEATURES)

    if tuple(model.input_shape) != expected_shape:
        raise ValueError(
            f"{model_name} has unexpected input shape "
            f"{model.input_shape}. "
            f"Expected {expected_shape}."
        )

    MODELS[model_name] = model


print()
print("All four models loaded successfully.")
print(f"Sequence length : {SEQUENCE_LENGTH}")
print(f"Feature count   : {NUM_FEATURES}")
print(f"Threshold       : {THRESHOLD}")
print("=" * 70)


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_columns(df: pd.DataFrame):
    """
    Verify that all 260 required model features are present.

    Extra columns are allowed because frontend/Dataset 2 may
    contain additional raw columns.
    """

    missing = [
        col for col in FEATURE_NAMES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Input is missing required LSTM features.\n"
            f"Missing count: {len(missing)}\n"
            f"Missing features: {missing[:20]}"
        )


# ============================================================
# CATEGORICAL ENCODING
# ============================================================

def encode_categorical_columns(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    for col, mapping in CATEGORICAL_MAPPINGS.items():

        if col not in df.columns:
            raise ValueError(
                f"Required categorical column missing: {col}"
            )

        def convert_value(value):

            # Missing value → Dataset-1 training mode

            if pd.isna(value):
                return CATEGORICAL_MODES[col]

            # Already numeric

            if isinstance(value, (int, float, np.integer, np.floating)):

                if np.isnan(value):
                    return CATEGORICAL_MODES[col]

                return float(value)

            # String representation

            value_string = str(value).strip()

            if value_string in mapping:
                return mapping[value_string]

            # Numeric-looking strings

            try:
                numeric_value = float(value_string)
                return numeric_value

            except ValueError:

                raise ValueError(
                    f"Unknown categorical value '{value}' "
                    f"for column '{col}'. "
                    f"Allowed values: {list(mapping.keys())}"
                )

        df[col] = df[col].apply(convert_value)

    return df


# ============================================================
# PREPROCESS RAW INPUT
# ============================================================

def preprocess_rows(raw_df: pd.DataFrame) -> np.ndarray:
    """
    Convert raw frontend/Dataset-2-like rows into the exact
    scaled 260-feature representation expected by the models.

    Returns:
        np.ndarray with shape:
        (number_of_rows, 260)
    """

    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError(
            "raw_df must be a pandas DataFrame."
        )

    if raw_df.empty:
        raise ValueError("Input DataFrame is empty.")

    df = raw_df.copy()

    # --------------------------------------------------------
    # Remove Label if supplied.
    # Label is NOT an input feature.
    # --------------------------------------------------------

    if "Label" in df.columns:
        df = df.drop(columns=["Label"])

    # --------------------------------------------------------
    # Verify exact required feature availability.
    # --------------------------------------------------------

    validate_columns(df)

    # --------------------------------------------------------
    # Select EXACT 260 training features in EXACT order.
    # --------------------------------------------------------

    df = df[FEATURE_NAMES].copy()

    # --------------------------------------------------------
    # Encode the four categorical columns.
    # --------------------------------------------------------

    df = encode_categorical_columns(df)

    # --------------------------------------------------------
    # Convert remaining columns to numeric.
    # --------------------------------------------------------

    for col in FEATURE_NAMES:

        if col in CATEGORICAL_MAPPINGS:
            continue

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Replace infinite values with NaN.
    # --------------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Training-only median imputation.
    #
    # IMPORTANT:
    # These medians come ONLY from Dataset 1 training data.
    # --------------------------------------------------------

    for col in FEATURE_NAMES:

        if df[col].isna().any():

            median_value = TRAIN_MEDIANS[col]

            if pd.isna(median_value):
                raise ValueError(
                    f"Training median is NaN for feature: {col}"
                )

            df[col] = df[col].fillna(median_value)

    # --------------------------------------------------------
    # Final validation before scaling.
    # --------------------------------------------------------

    if df.isna().any().any():
        raise ValueError(
            "NaN values remain after training-median imputation."
        )

    if np.isinf(df.to_numpy(dtype=np.float64)).any():
        raise ValueError(
            "Infinite values remain before scaling."
        )

    # --------------------------------------------------------
    # Convert to numpy.
    # --------------------------------------------------------

    X = df.to_numpy(dtype=np.float32)

    if X.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} features, "
            f"got {X.shape[1]}."
        )

    # --------------------------------------------------------
    # Apply Dataset-1 TRAINING scaler.
    #
    # IMPORTANT:
    # scaler.transform ONLY.
    # NEVER scaler.fit or fit_transform here.
    # --------------------------------------------------------

    X_scaled = SCALER.transform(X).astype(np.float32)

    # --------------------------------------------------------
    # Final scaled-data validation.
    # --------------------------------------------------------

    if np.isnan(X_scaled).any():
        raise ValueError(
            "NaN values detected after scaling."
        )

    if np.isinf(X_scaled).any():
        raise ValueError(
            "Infinite values detected after scaling."
        )

    return X_scaled


# ============================================================
# PREDICT COMPLETE 10-ROW WINDOW
# ============================================================

def predict_window(raw_df: pd.DataFrame) -> dict:
    """
    Predict using exactly 10 chronological rows.

    Input:
        raw_df = DataFrame containing at least 10 rows.

    The LAST 10 rows are used for the prediction.

    Returns a JSON-friendly dictionary.
    """

    if len(raw_df) != SEQUENCE_LENGTH:
        raise ValueError(
            f"Exactly {SEQUENCE_LENGTH} rows are required. "
            f"Received {len(raw_df)}."
        )

    X_scaled = preprocess_rows(raw_df)

    # Shape:
    # (10, 260)
    if X_scaled.shape != (SEQUENCE_LENGTH, NUM_FEATURES):
        raise ValueError(
            f"Expected scaled window shape "
            f"({SEQUENCE_LENGTH}, {NUM_FEATURES}), "
            f"got {X_scaled.shape}"
        )

    # Add batch dimension:
    #
    # (10,260) → (1,10,260)

    X_sequence = np.expand_dims(
        X_scaled,
        axis=0
    ).astype(np.float32)

    results = {}

    for model_name, model in MODELS.items():

        probability = float(
            model.predict(
                X_sequence,
                verbose=0
            ).reshape(-1)[0]
        )

        prediction = int(
            probability >= THRESHOLD
        )

        results[model_name] = {
            "probability": probability,
            "prediction": prediction,
            "class": (
                "Attack"
                if prediction == 1
                else "Normal"
            )
        }

    # --------------------------------------------------------
    # Primary model
    #
    # Current offline Dataset-2 evaluation indicates
    # LSTM + EO as the strongest overall model.
    # --------------------------------------------------------

    primary = results["LSTM + EO"]

    return {
        "primary_model": "LSTM + EO",
        "primary_probability": primary["probability"],
        "primary_prediction": primary["prediction"],
        "primary_class": primary["class"],
        "models": results,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_count": NUM_FEATURES,
        "threshold": THRESHOLD,
    }


# ============================================================
# ROLLING 10-ROW BUFFER
# ============================================================

class LSTMInferenceBuffer:
    """
    Maintains a rolling chronological buffer of 10 rows.

    Useful for a frontend receiving one measurement row at a time.

    Prediction is produced only after 10 rows have been collected.
    """

    def __init__(self):

        self.buffer = deque(
            maxlen=SEQUENCE_LENGTH
        )

    def reset(self):

        self.buffer.clear()

    def add_row(self, raw_row):
        """
        Add one raw input row.

        raw_row can be:
            - pandas Series
            - dictionary
            - one-row DataFrame

        Returns:
            None until 10 rows exist.

            Once 10 rows exist:
            prediction dictionary.
        """

        if isinstance(raw_row, pd.Series):
            row_df = raw_row.to_frame().T

        elif isinstance(raw_row, dict):
            row_df = pd.DataFrame([raw_row])

        elif isinstance(raw_row, pd.DataFrame):

            if len(raw_row) != 1:
                raise ValueError(
                    "add_row() requires exactly one row."
                )

            row_df = raw_row.copy()

        else:
            raise TypeError(
                "raw_row must be a dict, Series, "
                "or one-row DataFrame."
            )

        self.buffer.append(row_df.iloc[0].to_dict())

        # Not enough timesteps yet.

        if len(self.buffer) < SEQUENCE_LENGTH:

            return {
                "ready": False,
                "rows_collected": len(self.buffer),
                "rows_required": SEQUENCE_LENGTH,
                "message": (
                    f"Waiting for "
                    f"{SEQUENCE_LENGTH - len(self.buffer)} "
                    f"more timestep(s)."
                )
            }

        # Create 10-row DataFrame.

        window_df = pd.DataFrame(
            list(self.buffer)
        )

        prediction = predict_window(
            window_df
        )

        prediction["ready"] = True
        prediction["rows_collected"] = len(
            self.buffer
        )

        return prediction


# ============================================================
# SIMPLE TEST FUNCTION
# ============================================================

def test_with_dataframe(test_df: pd.DataFrame):
    """
    Convenience function for testing with a DataFrame
    containing at least 10 rows.

    No training occurs.
    """

    if len(test_df) < SEQUENCE_LENGTH:
        raise ValueError(
            f"At least {SEQUENCE_LENGTH} rows required."
        )

    window = test_df.iloc[
        :SEQUENCE_LENGTH
    ].copy()

    return predict_window(window)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("LSTM INFERENCE MODULE READY")
    print("=" * 70)

    print("Models loaded:")

    for name in MODELS:
        print(f"  ✓ {name}")

    print()
    print(f"Features       : {len(FEATURE_NAMES)}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Threshold      : {THRESHOLD}")
    print()
    print("No model training is performed by this module.")
    print("No scaler fitting is performed by this module.")
    print("No Dataset-2 statistics are used.")
    print("=" * 70)
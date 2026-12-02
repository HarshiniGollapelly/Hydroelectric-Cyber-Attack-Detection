# ============================================================
# SHAP EXPLAINABILITY FOR TOPSIS-SELECTED LSTM MODEL
# AI-Based Critical Infrastructure Cybersecurity Assistant
# ============================================================

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import shap


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT"
)

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 10
THRESHOLD = 0.50

SELECTED_MODEL = "LSTM + EO"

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
    MODELS_DIR /
    "lstm_feature_names_260.pkl"
)

SCALER_PATH = (
    MODELS_DIR /
    "scaler_lstm_260.pkl"
)

MEDIANS_PATH = (
    MODELS_DIR /
    "train_medians_lstm_260.pkl"
)


# ============================================================
# 4. CATEGORICAL MAPPINGS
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
# 5. LOAD ARTIFACTS
# ============================================================

print("=" * 70)
print("SHAP EXPLAINABILITY")
print("=" * 70)

with open(
    FEATURE_NAMES_PATH,
    "rb"
) as f:

    FEATURE_NAMES = pickle.load(f)


with open(
    SCALER_PATH,
    "rb"
) as f:

    SCALER = pickle.load(f)


with open(
    MEDIANS_PATH,
    "rb"
) as f:

    TRAIN_MEDIANS = pickle.load(f)


print(
    "Number of features:",
    len(FEATURE_NAMES)
)


# ============================================================
# 6. LOAD SELECTED MODEL
# ============================================================

if SELECTED_MODEL not in MODEL_PATHS:

    raise ValueError(
        f"Unknown model: {SELECTED_MODEL}"
    )


MODEL_PATH = MODEL_PATHS[
    SELECTED_MODEL
]

print(
    "\nSelected model:",
    SELECTED_MODEL
)

print(
    "Model path:",
    MODEL_PATH
)


MODEL = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print(
    "Input shape:",
    MODEL.input_shape
)

print(
    "Output shape:",
    MODEL.output_shape
)


# ============================================================
# 7. PREPROCESS DATASET 2
# ============================================================

def preprocess_dataset2(df):

    df = df.copy()

    # --------------------------------------------------------
    # Remove label from model input
    # --------------------------------------------------------

    if "Label" in df.columns:

        df = df.drop(
            columns=["Label"]
        )

    # --------------------------------------------------------
    # Verify required features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing required features:\n"
            + "\n".join(
                missing_features
            )
        )

    # --------------------------------------------------------
    # Exact feature order
    # --------------------------------------------------------

    X = df[
        FEATURE_NAMES
    ].copy()

    # --------------------------------------------------------
    # Fixed categorical mapping
    # --------------------------------------------------------

    for column, mapping in (
        CATEGORY_MAPPINGS.items()
    ):

        if column in X.columns:

            X[column] = X[
                column
            ].map(mapping)

            X[column] = X[
                column
            ].fillna(
                TRAINING_MODES[column]
            )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # --------------------------------------------------------
    # Remove infinities
    # --------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Training-only medians
    # --------------------------------------------------------

    X = X.fillna(
        TRAIN_MEDIANS
    )

    if X.isnull().sum().sum() != 0:

        raise ValueError(
            "NaN values remain after "
            "training-median imputation."
        )

    # --------------------------------------------------------
    # Dataset-1 training scaler
    # --------------------------------------------------------

    X_scaled = SCALER.transform(X)

    return X_scaled.astype(
        np.float32
    )


# ============================================================
# 8. CREATE SEQUENCES
# ============================================================

def create_sequences(X):

    sequences = []

    for i in range(
        SEQUENCE_LENGTH - 1,
        len(X)
    ):

        sequences.append(
            X[
                i - SEQUENCE_LENGTH + 1:
                i + 1
            ]
        )

    return np.asarray(
        sequences,
        dtype=np.float32
    )


# ============================================================
# 9. LOAD DATASET 2
# ============================================================

DATASET_PATH = (
    DATA_DIR /
    "dataset2_100k.csv"
)

print(
    "\nLoading:",
    DATASET_PATH
)

df = pd.read_csv(
    DATASET_PATH
)

print(
    "Dataset shape:",
    df.shape
)


# ============================================================
# 10. PREPROCESS
# ============================================================

X_scaled = preprocess_dataset2(
    df
)

print(
    "Scaled shape:",
    X_scaled.shape
)


# ============================================================
# 11. CREATE 10-TIMESTEP SEQUENCES
# ============================================================

X_sequences = create_sequences(
    X_scaled
)

print(
    "Sequence shape:",
    X_sequences.shape
)


# ============================================================
# 12. SELECT ONE SAMPLE TO EXPLAIN
# ============================================================

# Explain the final complete sequence.
sample_index = len(X_sequences) - 1

X_sample = X_sequences[
    sample_index:sample_index + 1
]

print(
    "\nSample index:",
    sample_index
)

print(
    "Sample shape:",
    X_sample.shape
)


# ============================================================
# 13. MODEL PREDICTION
# ============================================================

prediction_probability = MODEL.predict(
    X_sample,
    verbose=0
).reshape(-1)[0]

prediction_class = int(
    prediction_probability >= THRESHOLD
)

prediction_label = (
    "Attack"
    if prediction_class == 1
    else "Normal"
)


print("\n" + "=" * 70)
print("MODEL PREDICTION")
print("=" * 70)

print(
    "Model:",
    SELECTED_MODEL
)

print(
    "Probability:",
    f"{prediction_probability:.6f}"
)

print(
    "Prediction:",
    prediction_class
)

print(
    "Class:",
    prediction_label
)


# ============================================================
# 14. SHAP EXPLAINER
# ============================================================

print("\n" + "=" * 70)
print("CREATING SHAP EXPLAINER")
print("=" * 70)

print(
    "Using SHAP GradientExplainer..."
)

explainer = shap.GradientExplainer(
    MODEL,
    X_sequences[
        :min(100, len(X_sequences))
    ]
)


# ============================================================
# 15. CALCULATE SHAP VALUES
# ============================================================

print(
    "Calculating SHAP values..."
)

shap_values = explainer.shap_values(
    X_sample
)


# ============================================================
# 16. HANDLE SHAP OUTPUT FORMAT
# ============================================================

if isinstance(
    shap_values,
    list
):

    shap_array = shap_values[0]

else:

    shap_array = shap_values


shap_array = np.asarray(
    shap_array
)


# Some SHAP versions may return:
# (samples, timesteps, features, outputs)

if shap_array.ndim == 4:

    shap_array = shap_array[..., 0]


print(
    "SHAP array shape:",
    shap_array.shape
)


# ============================================================
# 17. REMOVE SAMPLE DIMENSION
# ============================================================

sample_shap = shap_array[0]


# Expected:
# (10, 260)

print(
    "Single sample SHAP shape:",
    sample_shap.shape
)


# ============================================================
# 18. AGGREGATE ACROSS TIMESTEPS
# ============================================================

# A feature can contribute at multiple timesteps.
# Aggregate using mean absolute SHAP value.

feature_importance = np.mean(
    np.abs(sample_shap),
    axis=0
)


# ============================================================
# 19. CREATE FEATURE IMPORTANCE TABLE
# ============================================================

importance_df = pd.DataFrame({

    "Feature":
        FEATURE_NAMES,

    "Mean_Absolute_SHAP":
        feature_importance,

})


importance_df = importance_df.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
).reset_index(
    drop=True
)


importance_df[
    "Rank"
] = np.arange(
    1,
    len(importance_df) + 1
)


# ============================================================
# 20. SAVE ALL FEATURE IMPORTANCE
# ============================================================

all_output_path = (
    OUTPUT_DIR /
    "shap_feature_importance.csv"
)

importance_df.to_csv(
    all_output_path,
    index=False
)


# ============================================================
# 21. TOP 20 FEATURES
# ============================================================

top20 = importance_df.head(
    20
).copy()


top20_output_path = (
    OUTPUT_DIR /
    "shap_top20_features.csv"
)

top20.to_csv(
    top20_output_path,
    index=False
)


# ============================================================
# 22. DISPLAY TOP FEATURES
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 SHAP FEATURES")
print("=" * 70)

print(
    top20[
        [
            "Rank",
            "Feature",
            "Mean_Absolute_SHAP"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# 23. SAVE PREDICTION + SHAP SUMMARY
# ============================================================

summary = pd.DataFrame([{

    "Model":
        SELECTED_MODEL,

    "Sample_Index":
        sample_index,

    "Probability":
        float(prediction_probability),

    "Prediction":
        prediction_class,

    "Class":
        prediction_label,

    "Sequence_Length":
        SEQUENCE_LENGTH,

    "Feature_Count":
        len(FEATURE_NAMES),

    "Threshold":
        THRESHOLD,

}])

summary_path = (
    OUTPUT_DIR /
    "shap_prediction_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 24. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("SHAP ANALYSIS COMPLETED")
print("=" * 70)

print(
    "Model explained:",
    SELECTED_MODEL
)

print(
    "Prediction:",
    prediction_label
)

print(
    "Probability:",
    f"{prediction_probability:.6f}"
)

print(
    "\nSaved files:"
)

print(
    "1.",
    all_output_path
)

print(
    "2.",
    top20_output_path
)

print(
    "3.",
    summary_path
)

print(
    "\nNo model training performed."
)

print(
    "No scaler fitting performed."
)

print(
    "SHAP explanation generated "
    "from the existing trained model."
)

print(
    "=" * 70
)
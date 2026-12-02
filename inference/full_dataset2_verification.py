from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT"
)

DATASET2 = (
    PROJECT_ROOT
    / "data"
    / "dataset2_100k.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FIXED DEPLOYMENT SETTINGS
# ============================================================

SEQUENCE_LENGTH = 10
N_FEATURES = 260
THRESHOLD = 0.5


# ============================================================
# MODEL PATHS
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
# DEPLOYMENT ARTIFACT PATHS
# ============================================================

FEATURE_FILE = (
    MODELS_DIR
    / "lstm_feature_names_260.pkl"
)

SCALER_FILE = (
    MODELS_DIR
    / "scaler_lstm_260.pkl"
)

MEDIANS_FILE = (
    MODELS_DIR
    / "train_medians_lstm_260.pkl"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("FULL DATASET 2 DEPLOYMENT VERIFICATION")
print("=" * 80)

print()
print("This script performs inference only.")
print("No model training.")
print("No scaler fitting.")
print("No Dataset 2 statistics.")
print()

print(f"Project root : {PROJECT_ROOT}")
print(f"Dataset 2    : {DATASET2}")
print(f"Features     : {N_FEATURES}")
print(f"Sequence     : {SEQUENCE_LENGTH}")
print(f"Threshold    : {THRESHOLD}")
print()


# ============================================================
# 1. LOAD DEPLOYMENT ARTIFACTS
# ============================================================

print("=" * 80)
print("1. LOADING DEPLOYMENT ARTIFACTS")
print("=" * 80)


# Feature names
with open(
    FEATURE_FILE,
    "rb"
) as f:

    feature_names = pickle.load(f)


# Scaler
with open(
    SCALER_FILE,
    "rb"
) as f:

    scaler = pickle.load(f)


# Training medians
with open(
    MEDIANS_FILE,
    "rb"
) as f:

    train_medians = pickle.load(f)


print(
    f"Feature names loaded: {len(feature_names)}"
)

print(
    f"Scaler features     : {scaler.n_features_in_}"
)

print(
    f"Training medians    : {len(train_medians)}"
)


# ============================================================
# ARTIFACT VALIDATION
# ============================================================

if len(feature_names) != N_FEATURES:

    raise ValueError(
        f"Expected {N_FEATURES} feature names, "
        f"found {len(feature_names)}"
    )


if scaler.n_features_in_ != N_FEATURES:

    raise ValueError(
        f"Scaler expects "
        f"{scaler.n_features_in_} features, "
        f"not {N_FEATURES}"
    )


if len(train_medians) != N_FEATURES:

    raise ValueError(
        f"Expected {N_FEATURES} training medians, "
        f"found {len(train_medians)}"
    )


print()
print("Deployment artifacts verified.")
print()


# ============================================================
# 2. LOAD ALL FOUR MODELS
# ============================================================

print("=" * 80)
print("2. LOADING FOUR SAVED LSTM MODELS")
print("=" * 80)

models = {}


for model_name, model_path in MODEL_PATHS.items():

    print(
        f"Loading: {model_name}"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    models[model_name] = model

    print(
        f"  Input shape : {model.input_shape}"
    )

    print(
        f"  Output shape: {model.output_shape}"
    )

    print(
        f"  Parameters  : {model.count_params()}"
    )

    # Verify expected input
    if model.input_shape[1:] != (
        SEQUENCE_LENGTH,
        N_FEATURES
    ):

        raise ValueError(
            f"{model_name} has unexpected input "
            f"shape: {model.input_shape}"
        )

    print()


print("All four models loaded successfully.")
print()


# ============================================================
# 3. LOAD DATASET 2
# ============================================================

print("=" * 80)
print("3. LOADING DATASET 2")
print("=" * 80)

if not DATASET2.exists():

    raise FileNotFoundError(
        f"Dataset 2 not found: {DATASET2}"
    )


df = pd.read_csv(DATASET2)

print(
    f"Raw Dataset 2 shape: {df.shape}"
)

if "Label" not in df.columns:

    raise ValueError(
        "Dataset 2 does not contain Label column."
    )


# Preserve labels
y_raw = (
    df["Label"]
    .astype(np.int32)
    .to_numpy()
)


# Remove Label from features
X_raw = df.drop(
    columns=["Label"]
).copy()


print(
    f"Raw feature count: {X_raw.shape[1]}"
)

print()
print("Raw label distribution:")

print(
    pd.Series(y_raw)
    .value_counts()
    .sort_index()
)

print()


# ============================================================
# 4. EXACT 260-FEATURE ALIGNMENT
# ============================================================

print("=" * 80)
print("4. ALIGNING DATASET 2 TO EXACT 260 FEATURES")
print("=" * 80)


missing_features = [
    feature
    for feature in feature_names
    if feature not in X_raw.columns
]


extra_features = [
    feature
    for feature in X_raw.columns
    if feature not in feature_names
]


print(
    f"Missing required features: "
    f"{len(missing_features)}"
)

print(
    f"Extra Dataset 2 features: "
    f"{len(extra_features)}"
)


if missing_features:

    print()
    print("Missing features:")

    for feature in missing_features:

        print(
            f"  {feature}"
        )

    raise ValueError(
        "Dataset 2 is missing required features."
    )


# IMPORTANT:
# Exact training feature order.
X = X_raw[
    feature_names
].copy()


print(
    f"Aligned Dataset 2 shape: {X.shape}"
)

print()


# ============================================================
# 5. FIXED CATEGORICAL MAPPINGS
# ============================================================

print("=" * 80)
print("5. APPLYING FIXED CATEGORICAL MAPPINGS")
print("=" * 80)


mappings = {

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


# Dataset 1 training modes
categorical_modes = {

    "common[0].Md": 1,
    "common[0].Opt": 0,
    "common[0].Vr": 0,
    "common[0].SN": 0,
}


for column, mapping in mappings.items():

    if column not in X.columns:

        raise ValueError(
            f"Categorical column missing: {column}"
        )

    X[column] = X[column].map(mapping)

    X[column] = X[column].fillna(
        categorical_modes[column]
    )

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )


print(
    "Categorical mapping completed."
)

print()


# ============================================================
# 6. NUMERIC CONVERSION
# ============================================================

print("=" * 80)
print("6. NUMERIC CONVERSION AND IMPUTATION")
print("=" * 80)


# Convert every feature to numeric
for column in X.columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )


# Replace infinite values
X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


missing_before = int(
    X.isnull()
    .sum()
    .sum()
)


print(
    f"Missing values before imputation: "
    f"{missing_before}"
)


# IMPORTANT:
# ONLY Dataset 1 TRAINING medians.
X = X.fillna(
    train_medians
)


missing_after = int(
    X.isnull()
    .sum()
    .sum()
)


print(
    f"Missing values after imputation : "
    f"{missing_after}"
)


if missing_after != 0:

    raise ValueError(
        "Missing values remain after "
        "training-median imputation."
    )


if np.isinf(
    X.to_numpy(
        dtype=np.float32
    )
).any():

    raise ValueError(
        "Infinite values remain."
    )


print(
    f"Final cleaned shape: {X.shape}"
)

print()


# ============================================================
# 7. SCALE USING TRAINING-ONLY SCALER
# ============================================================

print("=" * 80)
print("7. APPLYING TRAINING-ONLY SCALER")
print("=" * 80)


# Keep DataFrame and exact feature names.
X_scaled_df = pd.DataFrame(

    scaler.transform(X),

    columns=feature_names,

    index=X.index,
)


X_scaled = X_scaled_df.to_numpy(
    dtype=np.float32
)


print(
    f"Scaled shape: {X_scaled.shape}"
)

print(
    f"NaN count   : "
    f"{np.isnan(X_scaled).sum()}"
)

print(
    f"Inf count   : "
    f"{np.isinf(X_scaled).sum()}"
)

print()


# ============================================================
# 8. CREATE SEQUENCES
# ============================================================

print("=" * 80)
print("8. CREATING 10-TIMESTEP SEQUENCES")
print("=" * 80)


n_samples = len(X_scaled)

n_sequences = (
    n_samples
    - SEQUENCE_LENGTH
    + 1
)


X_seq = np.empty(

    (
        n_sequences,
        SEQUENCE_LENGTH,
        N_FEATURES
    ),

    dtype=np.float32
)


for i in range(n_sequences):

    X_seq[i] = X_scaled[
        i :
        i + SEQUENCE_LENGTH
    ]


# Label corresponds to final timestep.
y_seq = y_raw[
    SEQUENCE_LENGTH - 1 :
]


print(
    f"Sequence shape: {X_seq.shape}"
)

print(
    f"Label shape   : {y_seq.shape}"
)

print()
print("Sequence label distribution:")

print(
    pd.Series(y_seq)
    .value_counts()
    .sort_index()
)

print()


# ============================================================
# VERIFY EXPECTED SHAPE
# ============================================================

expected_shape = (
    99991,
    10,
    260
)


if X_seq.shape != expected_shape:

    raise ValueError(

        f"Unexpected sequence shape: "
        f"{X_seq.shape}. "

        f"Expected: "
        f"{expected_shape}"
    )


if len(y_seq) != 99991:

    raise ValueError(
        f"Expected 99991 labels, "
        f"found {len(y_seq)}"
    )


print(
    "Sequence verification: PASSED"
)

print()


# ============================================================
# 9. RUN INFERENCE
# ============================================================

print("=" * 80)
print("9. RUNNING FULL DATASET 2 INFERENCE")
print("=" * 80)

print(
    f"Total sequences per model: "
    f"{len(X_seq)}"
)

print()


results = {}


for model_name, model in models.items():

    print()
    print("-" * 80)
    print(
        f"RUNNING: {model_name}"
    )
    print("-" * 80)


    y_prob = model.predict(

        X_seq,

        batch_size=128,

        verbose=1
    ).reshape(-1)


    y_pred = (
        y_prob >= THRESHOLD
    ).astype(np.int32)


    results[model_name] = {

        "probability": y_prob,

        "prediction": y_pred,
    }


    print()
    print(
        f"Probability range: "
        f"{y_prob.min():.6f} - "
        f"{y_prob.max():.6f}"
    )

    print(
        f"Predicted Normal (0): "
        f"{(y_pred == 0).sum()}"
    )

    print(
        f"Predicted Attack (1): "
        f"{(y_pred == 1).sum()}"
    )


# ============================================================
# 10. EVALUATION
# ============================================================

print()
print("=" * 80)
print("10. DATASET 2 EVALUATION")
print("=" * 80)


metrics_rows = []


for model_name, result in results.items():

    y_prob = result[
        "probability"
    ]

    y_pred = result[
        "prediction"
    ]


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(

        y_seq,

        y_pred,

        labels=[0, 1]
    ).ravel()


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(

        y_seq,

        y_pred
    )


    precision = precision_score(

        y_seq,

        y_pred,

        zero_division=0
    )


    recall = recall_score(

        y_seq,

        y_pred,

        zero_division=0
    )


    f1 = f1_score(

        y_seq,

        y_pred,

        zero_division=0
    )


    specificity = (
        tn /
        (tn + fp)
    )


    mcc = matthews_corrcoef(

        y_seq,

        y_pred
    )


    roc_auc = roc_auc_score(

        y_seq,

        y_prob
    )


    # --------------------------------------------------------
    # STORE
    # --------------------------------------------------------

    metrics_rows.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "Specificity": specificity,

        "MCC": mcc,

        "ROC-AUC": roc_auc,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp,
    })


    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print()
    print(
        model_name
    )

    print(
        "-" * 60
    )

    print(
        f"Accuracy    : "
        f"{accuracy:.6f}"
    )

    print(
        f"Precision   : "
        f"{precision:.6f}"
    )

    print(
        f"Recall      : "
        f"{recall:.6f}"
    )

    print(
        f"F1          : "
        f"{f1:.6f}"
    )

    print(
        f"Specificity : "
        f"{specificity:.6f}"
    )

    print(
        f"MCC         : "
        f"{mcc:.6f}"
    )

    print(
        f"ROC-AUC     : "
        f"{roc_auc:.6f}"
    )

    print()

    print(
        "Confusion Matrix:"
    )

    print(
        f"TN = {tn}"
    )

    print(
        f"FP = {fp}"
    )

    print(
        f"FN = {fn}"
    )

    print(
        f"TP = {tp}"
    )


# ============================================================
# 11. SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame(
    metrics_rows
)


metrics_file = (
    OUTPUT_DIR
    / "dataset2_deployment_verification.csv"
)


metrics_df.to_csv(

    metrics_file,

    index=False
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({

    "True_Label": y_seq,

    "LSTM_Baseline_Probability":
        results[
            "LSTM Baseline"
        ]["probability"],

    "LSTM_Baseline_Prediction":
        results[
            "LSTM Baseline"
        ]["prediction"],

    "LSTM_EO_Probability":
        results[
            "LSTM + EO"
        ]["probability"],

    "LSTM_EO_Prediction":
        results[
            "LSTM + EO"
        ]["prediction"],

    "LSTM_GRU_Probability":
        results[
            "LSTM + GRU"
        ]["probability"],

    "LSTM_GRU_Prediction":
        results[
            "LSTM + GRU"
        ]["prediction"],

    "LSTM_GRU_EO_Probability":
        results[
            "LSTM + GRU + EO"
        ]["probability"],

    "LSTM_GRU_EO_Prediction":
        results[
            "LSTM + GRU + EO"
        ]["prediction"],
})


predictions_file = (
    OUTPUT_DIR
    / "dataset2_deployment_predictions.csv"
)


predictions_df.to_csv(

    predictions_file,

    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("11. FINAL VERIFICATION SUMMARY")
print("=" * 80)

print()

print(
    metrics_df.to_string(
        index=False
    )
)

print()

print(
    f"Metrics saved to:"
)

print(
    metrics_file
)

print()

print(
    f"Predictions saved to:"
)

print(
    predictions_file
)

print()
print(
    "No model training was performed."
)

print(
    "No scaler fitting was performed."
)

print(
    "No Dataset 2 statistics were used "
    "for imputation or scaling."
)

print(
    "Feature order remained locked to "
    "the 260 training features."
)

print(
    "Sequence length remained locked at 10."
)

print(
    f"Decision threshold remained locked at "
    f"{THRESHOLD}."
)

print()
print("=" * 80)
print("FULL DATASET 2 DEPLOYMENT VERIFICATION COMPLETED")
print("=" * 80)
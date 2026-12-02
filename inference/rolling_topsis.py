# ============================================================
# ROLLING TOPSIS MODEL SELECTION
# ============================================================
#
# Purpose:
#   Evaluate four saved LSTM-based models on an unseen dataset,
#   calculate seven evaluation metrics over rolling windows,
#   and use TOPSIS to select the best-performing model.
#
# Models:
#   1. LSTM Baseline
#   2. LSTM + EO
#   3. LSTM + GRU
#   4. LSTM + GRU + EO
#
# Evaluation:
#   Accuracy
#   Precision
#   Recall
#   F1-score
#   Specificity
#   MCC
#   ROC-AUC
#
# TOPSIS:
#   - All seven criteria are benefit criteria.
#   - Equal weights are used.
#   - Vector normalization is used.
#   - Zero-denominator criteria are handled safely.
#
# Deployment rules:
#   - No model training.
#   - No scaler fitting.
#   - No Dataset 2 statistics used for preprocessing.
#   - Feature order locked to 260 Dataset 1 training features.
#   - Sequence length = 10.
#   - Prediction threshold = 0.50.
#
# Rolling configuration:
#   TOPSIS refresh interval = 500 observations.
#   Rolling evaluation window = 500 complete sequences.
#
# ============================================================

import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT")

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

SEQUENCE_LENGTH = 10
THRESHOLD = 0.50

REFRESH_INTERVAL = 500
ROLLING_WINDOW_SIZE = 500


# ============================================================
# MODEL DEFINITIONS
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
# DEPLOYMENT ARTIFACTS
# ============================================================

FEATURE_NAMES_PATH = (
    MODELS_DIR / "lstm_feature_names_260.pkl"
)

SCALER_PATH = (
    MODELS_DIR / "scaler_lstm_260.pkl"
)

TRAIN_MEDIANS_PATH = (
    MODELS_DIR / "train_medians_lstm_260.pkl"
)


# ============================================================
# REQUIRED METRICS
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


# All seven metrics are benefit criteria.
# Higher is better.

CRITERION_TYPES = [
    "benefit",
    "benefit",
    "benefit",
    "benefit",
    "benefit",
    "benefit",
    "benefit",
]


# Equal weights for all seven criteria.

WEIGHTS = np.ones(len(METRIC_NAMES), dtype=float) / len(METRIC_NAMES)


# ============================================================
# FIXED CATEGORICAL MAPPINGS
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


# Dataset 1 training modes.

TRAINING_MODES = {

    "common[0].Md": 1,

    "common[0].Opt": 0,

    "common[0].Vr": 0,

    "common[0].SN": 0,
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_separator():
    print("=" * 75)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ============================================================
# LOAD DEPLOYMENT ARTIFACTS
# ============================================================

def load_deployment_artifacts():

    print_separator()
    print("LOADING DEPLOYMENT ARTIFACTS")
    print_separator()

    if not FEATURE_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Missing feature artifact:\n{FEATURE_NAMES_PATH}"
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Missing scaler artifact:\n{SCALER_PATH}"
        )

    if not TRAIN_MEDIANS_PATH.exists():
        raise FileNotFoundError(
            f"Missing training medians artifact:\n{TRAIN_MEDIANS_PATH}"
        )

    feature_names = load_pickle(FEATURE_NAMES_PATH)
    scaler = load_pickle(SCALER_PATH)
    train_medians = load_pickle(TRAIN_MEDIANS_PATH)

    print(f"Locked features : {len(feature_names)}")
    print(f"Scaler features : {scaler.n_features_in_}")
    print(f"Training medians : {len(train_medians)}")

    if len(feature_names) != 260:
        raise ValueError(
            f"Expected 260 locked features, "
            f"found {len(feature_names)}."
        )

    if scaler.n_features_in_ != 260:
        raise ValueError(
            f"Expected scaler with 260 features, "
            f"found {scaler.n_features_in_}."
        )

    if len(train_medians) != 260:
        raise ValueError(
            f"Expected 260 training medians, "
            f"found {len(train_medians)}."
        )

    return feature_names, scaler, train_medians


# ============================================================
# LOAD FOUR SAVED MODELS
# ============================================================

def load_models():

    print()
    print_separator()
    print("LOADING FOUR SAVED MODELS")
    print_separator()

    models = {}

    for model_name, model_path in MODEL_PATHS.items():

        print()
        print(f"Loading {model_name}...")

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing model:\n{model_path}"
            )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        print(f"Input shape : {model.input_shape}")
        print(f"Output shape: {model.output_shape}")

        expected_input = (None, SEQUENCE_LENGTH, 260)

        if model.input_shape != expected_input:
            raise ValueError(
                f"{model_name} has unexpected input shape "
                f"{model.input_shape}. "
                f"Expected {expected_input}."
            )

        models[model_name] = model

    print()
    print("All four models loaded successfully.")

    return models


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(dataset_path):

    print()
    print_separator()
    print("LOADING EVALUATION DATASET")
    print_separator()

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    print(f"Dataset shape: {df.shape}")

    if "Label" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'Label' column."
        )

    print(f"Raw feature count: {df.shape[1] - 1}")

    print()
    print("Label distribution:")
    print(df["Label"].value_counts().sort_index())

    return df


# ============================================================
# ALIGN DATASET TO 260 LOCKED FEATURES
# ============================================================

def align_features(df, feature_names):

    print()
    print_separator()
    print("ALIGNING TO LOCKED 260 FEATURES")
    print_separator()

    X = df.drop(columns=["Label"], errors="ignore").copy()

    missing_features = [
        col for col in feature_names
        if col not in X.columns
    ]

    if missing_features:
        print()
        print("Missing required features:")

        for feature in missing_features:
            print(f"  {feature}")

        raise ValueError(
            f"Dataset is missing "
            f"{len(missing_features)} required features."
        )

    # Ignore additional Dataset 2 columns.
    X = X[feature_names].copy()

    print(f"Aligned shape: {X.shape}")

    if X.shape[1] != 260:
        raise ValueError(
            f"Expected 260 features, "
            f"found {X.shape[1]}."
        )

    return X


# ============================================================
# PROCESS CATEGORICAL FEATURES
# ============================================================

def process_categorical_features(
    X,
    train_medians
):

    print()
    print_separator()
    print("PROCESSING CATEGORICAL FEATURES")
    print_separator()

    X = X.copy()

    for col, mapping in CATEGORY_MAPPINGS.items():

        if col not in X.columns:
            continue

        print()
        print(f"Processing: {col}")

        # Convert known string values using the fixed
        # Dataset 1-compatible mapping.
        X[col] = X[col].map(mapping)

        # Any missing/unknown categorical value receives
        # the Dataset 1 training mode.
        X[col] = X[col].fillna(
            TRAINING_MODES[col]
        )

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

        unique_values = sorted(
            X[col].dropna().unique().tolist()
        )

        print(f"Values: {unique_values}")

    # Convert every remaining feature to numeric.
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Replace infinities with NaN.
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    missing_before = int(
        X.isnull().sum().sum()
    )

    print()
    print(
        f"Missing values before imputation: "
        f"{missing_before}"
    )

    # IMPORTANT:
    # Imputation uses ONLY Dataset 1 training medians.
    for col in X.columns:

        if col in train_medians.index:
            X[col] = X[col].fillna(
                train_medians[col]
            )
        else:
            raise ValueError(
                f"No training median available for "
                f"feature: {col}"
            )

    missing_after = int(
        X.isnull().sum().sum()
    )

    print(
        f"Missing values after imputation: "
        f"{missing_after}"
    )

    if missing_after != 0:
        raise ValueError(
            "Missing values remain after "
            "training-median imputation."
        )

    return X


# ============================================================
# SCALE DATASET
# ============================================================

def scale_dataset(X, scaler):

    print()
    print_separator()
    print("SCALING")
    print_separator()

    # Pass DataFrame with feature names.
    # This avoids the sklearn warning about
    # missing feature names.

    X_scaled = scaler.transform(X)

    X_scaled = X_scaled.astype(
        np.float32
    )

    print(
        f"Scaled shape: {X_scaled.shape}"
    )

    print(
        f"NaN count: {np.isnan(X_scaled).sum()}"
    )

    print(
        f"Inf count: {np.isinf(X_scaled).sum()}"
    )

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
# CREATE 10-TIMESTEP SEQUENCES
# ============================================================

def create_sequences(
    X_data,
    y_data,
    sequence_length=10
):

    print()
    print_separator()
    print("CREATING 10-TIMESTEP SEQUENCES")
    print_separator()

    X_seq = []
    y_seq = []

    for i in range(
        sequence_length - 1,
        len(X_data)
    ):

        X_seq.append(
            X_data[
                i - sequence_length + 1:
                i + 1
            ]
        )

        y_seq.append(
            y_data[i]
        )

    X_seq = np.asarray(
        X_seq,
        dtype=np.float32
    )

    y_seq = np.asarray(
        y_seq,
        dtype=np.int32
    )

    print(
        f"Sequence shape: {X_seq.shape}"
    )

    print(
        f"Sequence labels: {y_seq.shape}"
    )

    expected_sequences = (
        len(X_data) - sequence_length + 1
    )

    if len(X_seq) != expected_sequences:
        raise ValueError(
            "Unexpected number of sequences."
        )

    return X_seq, y_seq


# ============================================================
# RUN FOUR MODELS
# ============================================================

def run_models(
    models,
    X_sequences
):

    print()
    print_separator()
    print("RUNNING FOUR MODELS")
    print_separator()

    probabilities = {}
    predictions = {}

    for model_name, model in models.items():

        print()
        print(f"Running: {model_name}")

        probability = model.predict(
            X_sequences,
            verbose=0
        ).reshape(-1)

        prediction = (
            probability >= THRESHOLD
        ).astype(np.int32)

        probabilities[model_name] = probability
        predictions[model_name] = prediction

        print(
            f"Probability range: "
            f"{probability.min():.6f} - "
            f"{probability.max():.6f}"
        )

        print(
            f"Predicted class 0: "
            f"{np.sum(prediction == 0)}"
        )

        print(
            f"Predicted class 1: "
            f"{np.sum(prediction == 1)}"
        )

    print()
    print(
        "Inference for all four models completed."
    )

    return probabilities, predictions


# ============================================================
# CALCULATE SEVEN METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_probability
):

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Accuracy
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # Precision
    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    # Recall
    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    # F1
    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    # Specificity
    if (tn + fp) > 0:
        specificity = tn / (tn + fp)
    else:
        specificity = 0.0

    # MCC
    try:
        mcc = matthews_corrcoef(
            y_true,
            y_pred
        )
    except Exception:
        mcc = 0.0

    # ROC-AUC requires both classes.
    unique_classes = np.unique(y_true)

    if len(unique_classes) == 2:

        try:
            roc_auc = roc_auc_score(
                y_true,
                y_probability
            )
        except Exception:
            roc_auc = 0.0

    else:
        roc_auc = np.nan

    metrics = {
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Specificity": float(specificity),
        "MCC": float(mcc),
        "ROC-AUC": float(roc_auc),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    return metrics


# ============================================================
# TOPSIS
# ============================================================

def run_topsis(
    metrics_df
):

    # --------------------------------------------------------
    # Extract metric matrix
    # --------------------------------------------------------

    matrix = metrics_df[
        METRIC_NAMES
    ].to_numpy(
        dtype=float
    )

    # --------------------------------------------------------
    # Handle NaN / infinite values
    # --------------------------------------------------------

    if not np.isfinite(matrix).all():

        raise ValueError(
            "TOPSIS metric matrix contains "
            "NaN or infinite values."
        )

    # --------------------------------------------------------
    # TOPSIS VECTOR NORMALIZATION
    # --------------------------------------------------------
    #
    # r_ij =
    #
    #       x_ij
    # ------------------
    # sqrt(sum_i x_ij²)
    #
    # A rolling window can produce a criterion where every
    # model has a value of zero.
    #
    # Example:
    #
    #   MCC = [0, 0, 0, 0]
    #
    # Its denominator is zero.
    #
    # Such a criterion provides no discriminating information
    # in this particular rolling window.
    #
    # Therefore:
    #
    #   normalized column = 0
    #
    # instead of terminating the entire experiment.
    # --------------------------------------------------------

    denominator = np.sqrt(
        np.sum(
            matrix ** 2,
            axis=0
        )
    )

    zero_denominator = (
        denominator == 0
    )

    if np.any(zero_denominator):

        zero_criteria = [
            METRIC_NAMES[j]
            for j in np.where(
                zero_denominator
            )[0]
        ]

        print()
        print(
            "WARNING: Zero TOPSIS normalization "
            "denominator detected."
        )

        print(
            "Non-informative criteria in this "
            f"window: {zero_criteria}"
        )

        print(
            "These criteria are assigned zero "
            "normalized values for this window."
        )

    # --------------------------------------------------------
    # Safe normalization
    # --------------------------------------------------------

    normalized = np.zeros_like(
        matrix,
        dtype=float
    )

    nonzero_columns = (
        ~zero_denominator
    )

    normalized[
        :,
        nonzero_columns
    ] = (
        matrix[
            :,
            nonzero_columns
        ]
        /
        denominator[
            nonzero_columns
        ]
    )

    # Zero-denominator columns remain zero.
    normalized[
        :,
        zero_denominator
    ] = 0.0

    # --------------------------------------------------------
    # Apply equal weights
    # --------------------------------------------------------

    weighted = (
        normalized * WEIGHTS
    )

    # --------------------------------------------------------
    # Determine ideal best and ideal worst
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
    # Distances from ideal solutions
    # --------------------------------------------------------

    distance_best = np.sqrt(
        np.sum(
            (
                weighted - ideal_best
            ) ** 2,
            axis=1
        )
    )

    distance_worst = np.sqrt(
        np.sum(
            (
                weighted - ideal_worst
            ) ** 2,
            axis=1
        )
    )

    # --------------------------------------------------------
    # TOPSIS closeness coefficient
    #
    # C_i =
    #
    #       D_i-
    # ----------------
    #       D_i+ + D_i-
    # --------------------------------------------------------

    distance_sum = (
        distance_best
        +
        distance_worst
    )

    topsis_scores = np.zeros(
        len(distance_sum),
        dtype=float
    )

    valid_distance = (
        distance_sum > 0
    )

    topsis_scores[
        valid_distance
    ] = (
        distance_worst[
            valid_distance
        ]
        /
        distance_sum[
            valid_distance
        ]
    )

    # --------------------------------------------------------
    # If all models are mathematically identical across all
    # criteria, every distance is zero.
    #
    # In that rare case all models receive 0.0.
    # No artificial preference is introduced.
    # --------------------------------------------------------

    completely_identical = (
        ~valid_distance
    ).all()

    if completely_identical:

        print()
        print(
            "WARNING: All models are identical "
            "with respect to the TOPSIS criteria "
            "in this window."
        )

        print(
            "All TOPSIS scores are set to 0.0."
        )

    # --------------------------------------------------------
    # Build result
    # --------------------------------------------------------

    result = metrics_df.copy()

    result["Distance_to_Ideal_Best"] = (
        distance_best
    )

    result["Distance_to_Ideal_Worst"] = (
        distance_worst
    )

    result["TOPSIS_Score"] = (
        topsis_scores
    )

    result = result.sort_values(
        "TOPSIS_Score",
        ascending=False
    ).reset_index(
        drop=True
    )

    result["TOPSIS_Rank"] = (
        np.arange(
            1,
            len(result) + 1
        )
    )

    return result


# ============================================================
# ROLLING TOPSIS
# ============================================================

def run_rolling_topsis(
    y_sequences,
    probabilities,
    predictions,
    total_observations
):

    print()
    print_separator()
    print("ROLLING TOPSIS SCHEDULE")
    print_separator()

    total_sequences = len(
        y_sequences
    )

    print(
        f"Total observations: "
        f"{total_observations}"
    )

    print(
        f"Total sequences: "
        f"{total_sequences}"
    )

    print(
        f"Refresh interval: "
        f"{REFRESH_INTERVAL}"
    )

    print(
        f"Rolling window: "
        f"{ROLLING_WINDOW_SIZE} sequences"
    )

    # --------------------------------------------------------
    # Generate observation-based refresh points.
    #
    # Because the first complete 10-timestep sequence ends
    # at observation 10, a refresh at observation N corresponds
    # to sequence index N - SEQUENCE_LENGTH.
    # --------------------------------------------------------

    refresh_points = list(
        range(
            REFRESH_INTERVAL,
            total_observations + 1,
            REFRESH_INTERVAL
        )
    )

    print(
        f"Number of TOPSIS refreshes: "
        f"{len(refresh_points)}"
    )

    print()
    print_separator()
    print("STARTING ROLLING TOPSIS")
    print_separator()

    all_metrics_records = []
    all_ranking_records = []
    selection_records = []

    current_selected_model = None

    valid_refresh_count = 0
    skipped_refresh_count = 0

    for refresh_number, observation_end in enumerate(
        refresh_points,
        start=1
    ):

        # ----------------------------------------------------
        # Convert observation endpoint to sequence endpoint.
        #
        # Observation 10 corresponds to sequence 1.
        #
        # Number of complete sequences available by observation
        # N:
        #
        #       N - 10 + 1
        #
        # Zero-based end index:
        #
        #       N - 10
        # ----------------------------------------------------

        sequence_end = (
            observation_end
            - SEQUENCE_LENGTH
        )

        if sequence_end < 0:
            continue

        sequence_end_exclusive = (
            sequence_end + 1
        )

        if (
            sequence_end_exclusive
            > total_sequences
        ):
            sequence_end_exclusive = (
                total_sequences
            )

        # ----------------------------------------------------
        # Rolling window
        # ----------------------------------------------------

        window_end = (
            sequence_end_exclusive
        )

        window_start = max(
            0,
            window_end
            - ROLLING_WINDOW_SIZE
        )

        y_window = y_sequences[
            window_start:window_end
        ]

        # Need enough complete sequences.
        if len(y_window) < ROLLING_WINDOW_SIZE:

            print()
            print(
                f"Refresh {refresh_number}: "
                "SKIPPED"
            )

            print(
                f"Observation end: "
                f"{observation_end}"
            )

            print(
                "Reason: insufficient complete "
                "sequences for a full rolling window."
            )

            skipped_refresh_count += 1

            continue

        # ----------------------------------------------------
        # Both classes are required.
        #
        # Accuracy alone could technically be calculated for
        # one-class data, but Recall/Specificity/MCC/ROC-AUC
        # would not provide a valid complete seven-metric
        # comparison.
        # ----------------------------------------------------

        unique_classes = np.unique(
            y_window
        )

        if len(unique_classes) < 2:

            print()
            print(
                f"Refresh {refresh_number}: "
                "SKIPPED"
            )

            print(
                f"Observation end: "
                f"{observation_end}"
            )

            print(
                "Reason: rolling window contains "
                "only one class."
            )

            skipped_refresh_count += 1

            continue

        # ----------------------------------------------------
        # Calculate metrics for all four models.
        # ----------------------------------------------------

        metric_rows = []

        for model_name in MODEL_PATHS.keys():

            probability_window = (
                probabilities[model_name][
                    window_start:window_end
                ]
            )

            prediction_window = (
                predictions[model_name][
                    window_start:window_end
                ]
            )

            metrics = calculate_metrics(
                y_window,
                prediction_window,
                probability_window
            )

            row = {
                "Model": model_name,

                "Refresh_Number": refresh_number,

                "Observation_Start": (
                    observation_end
                    - ROLLING_WINDOW_SIZE
                    + 1
                ),

                "Observation_End": (
                    observation_end
                ),

                "Window_Sequences": (
                    len(y_window)
                ),
            }

            for metric_name in METRIC_NAMES:
                row[metric_name] = (
                    metrics[metric_name]
                )

            row["TN"] = metrics["TN"]
            row["FP"] = metrics["FP"]
            row["FN"] = metrics["FN"]
            row["TP"] = metrics["TP"]

            metric_rows.append(row)

        metrics_df = pd.DataFrame(
            metric_rows
        )

        # ----------------------------------------------------
        # TOPSIS
        # ----------------------------------------------------

        topsis_df = run_topsis(
            metrics_df
        )

        valid_refresh_count += 1

        selected_model = (
            topsis_df.iloc[0]["Model"]
        )

        selected_score = float(
            topsis_df.iloc[0]["TOPSIS_Score"]
        )

        current_selected_model = (
            selected_model
        )

        # ----------------------------------------------------
        # Console output
        # ----------------------------------------------------

        print()
        print_separator()
        print(
            f"TOPSIS REFRESH "
            f"{refresh_number}/"
            f"{len(refresh_points)}"
        )
        print_separator()

        print(
            f"Observation range : "
            f"{observation_end - ROLLING_WINDOW_SIZE + 1}"
            f" - "
            f"{observation_end}"
        )

        print(
            f"Window sequences  : "
            f"{len(y_window)}"
        )

        print(
            f"Selected model    : "
            f"{selected_model}"
        )

        print(
            f"TOPSIS score      : "
            f"{selected_score:.6f}"
        )

        print()
        print("Ranking:")

        for _, row in topsis_df.iterrows():

            print(
                f"  {int(row['TOPSIS_Rank'])}. "
                f"{row['Model']} -> "
                f"{row['TOPSIS_Score']:.6f}"
            )

        # ----------------------------------------------------
        # Store metric records
        # ----------------------------------------------------

        for _, row in metrics_df.iterrows():

            record = row.to_dict()

            record["Selected_Model"] = (
                selected_model
            )

            record["Selected_TOPSIS_Score"] = (
                selected_score
            )

            all_metrics_records.append(
                record
            )

        # ----------------------------------------------------
        # Store ranking records
        # ----------------------------------------------------

        for _, row in topsis_df.iterrows():

            ranking_record = row.to_dict()

            ranking_record[
                "Selected_Model"
            ] = selected_model

            ranking_record[
                "Selected_TOPSIS_Score"
            ] = selected_score

            all_ranking_records.append(
                ranking_record
            )

        # ----------------------------------------------------
        # Store selection
        # ----------------------------------------------------

        selection_records.append({

            "Refresh_Number":
                refresh_number,

            "Observation_Start":
                observation_end
                - ROLLING_WINDOW_SIZE
                + 1,

            "Observation_End":
                observation_end,

            "Window_Sequences":
                len(y_window),

            "Selected_Model":
                selected_model,

            "TOPSIS_Score":
                selected_score,

            "LSTM_Baseline_Score":
                float(
                    topsis_df.loc[
                        topsis_df["Model"]
                        == "LSTM Baseline",
                        "TOPSIS_Score"
                    ].iloc[0]
                ),

            "LSTM_EO_Score":
                float(
                    topsis_df.loc[
                        topsis_df["Model"]
                        == "LSTM + EO",
                        "TOPSIS_Score"
                    ].iloc[0]
                ),

            "LSTM_GRU_Score":
                float(
                    topsis_df.loc[
                        topsis_df["Model"]
                        == "LSTM + GRU",
                        "TOPSIS_Score"
                    ].iloc[0]
                ),

            "LSTM_GRU_EO_Score":
                float(
                    topsis_df.loc[
                        topsis_df["Model"]
                        == "LSTM + GRU + EO",
                        "TOPSIS_Score"
                    ].iloc[0]
                ),
        })

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    metrics_output = (
        OUTPUT_DIR
        / "dataset2_rolling_topsis_metrics.csv"
    )

    ranking_output = (
        OUTPUT_DIR
        / "dataset2_rolling_topsis_ranking.csv"
    )

    selection_output = (
        OUTPUT_DIR
        / "dataset2_rolling_topsis_selection.csv"
    )

    metrics_result = pd.DataFrame(
        all_metrics_records
    )

    ranking_result = pd.DataFrame(
        all_ranking_records
    )

    selection_result = pd.DataFrame(
        selection_records
    )

    metrics_result.to_csv(
        metrics_output,
        index=False
    )

    ranking_result.to_csv(
        ranking_output,
        index=False
    )

    selection_result.to_csv(
        selection_output,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print()
    print_separator()
    print("ROLLING TOPSIS COMPLETED")
    print_separator()

    print(
        f"Total scheduled refreshes : "
        f"{len(refresh_points)}"
    )

    print(
        f"Valid TOPSIS refreshes    : "
        f"{valid_refresh_count}"
    )

    print(
        f"Skipped refreshes         : "
        f"{skipped_refresh_count}"
    )

    print()

    if len(selection_result) > 0:

        print(
            "Selected model by refresh:"
        )

        for _, row in selection_result.iterrows():

            print(
                f"  Refresh "
                f"{int(row['Refresh_Number']):3d}"
                f" | Observation "
                f"{int(row['Observation_End']):6d}"
                f" | "
                f"{row['Selected_Model']}"
                f" | TOPSIS = "
                f"{row['TOPSIS_Score']:.6f}"
            )

        print()

        print(
            "Final selected model: "
            f"{selection_result.iloc[-1]['Selected_Model']}"
        )

    else:

        print(
            "No valid TOPSIS refresh was available."
        )

    print()
    print("Output files:")

    print(
        f"  Metrics : {metrics_output}"
    )

    print(
        f"  Ranking : {ranking_output}"
    )

    print(
        f"  Selection: {selection_output}"
    )

    return (
        metrics_result,
        ranking_result,
        selection_result
    )


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=UserWarning
    )

    print_separator()
    print("ROLLING TOPSIS MODEL SELECTION")
    print_separator()

    # --------------------------------------------------------
    # Dataset argument
    # --------------------------------------------------------

    if len(sys.argv) < 2:

        print()
        print(
            "Usage:"
        )

        print(
            "python inference\\rolling_topsis.py "
            "data\\dataset2_100k.csv"
        )

        sys.exit(1)

    dataset_path = Path(
        sys.argv[1]
    )

    if not dataset_path.is_absolute():

        dataset_path = (
            PROJECT_ROOT
            / dataset_path
        )

    dataset_path = (
        dataset_path.resolve()
    )

    print()
    print(
        "Evaluation dataset:"
    )

    print(
        dataset_path
    )

    print()
    print(
        f"TOPSIS refresh interval : "
        f"{REFRESH_INTERVAL} observations"
    )

    print(
        f"Rolling evaluation window: "
        f"{ROLLING_WINDOW_SIZE} sequences"
    )

    print(
        f"Sequence length          : "
        f"{SEQUENCE_LENGTH}"
    )

    print(
        f"Prediction threshold     : "
        f"{THRESHOLD}"
    )

    # --------------------------------------------------------
    # Load artifacts
    # --------------------------------------------------------

    (
        feature_names,
        scaler,
        train_medians
    ) = load_deployment_artifacts()

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    models = load_models()

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_dataset(
        dataset_path
    )

    # --------------------------------------------------------
    # Extract labels
    # --------------------------------------------------------

    y = df["Label"].to_numpy(
        dtype=np.int32
    )

    # --------------------------------------------------------
    # Align features
    # --------------------------------------------------------

    X = align_features(
        df,
        feature_names
    )

    # --------------------------------------------------------
    # Process categorical columns
    # --------------------------------------------------------

    X = process_categorical_features(
        X,
        train_medians
    )

    # --------------------------------------------------------
    # Scale using Dataset 1 training scaler
    # --------------------------------------------------------

    X_scaled = scale_dataset(
        X,
        scaler
    )

    # --------------------------------------------------------
    # Create sequences
    # --------------------------------------------------------

    X_sequences, y_sequences = (
        create_sequences(
            X_scaled,
            y,
            SEQUENCE_LENGTH
        )
    )

    # --------------------------------------------------------
    # Run all four models
    # --------------------------------------------------------

    (
        probabilities,
        predictions
    ) = run_models(
        models,
        X_sequences
    )

    # --------------------------------------------------------
    # Rolling TOPSIS
    # --------------------------------------------------------

    run_rolling_topsis(
        y_sequences=y_sequences,
        probabilities=probabilities,
        predictions=predictions,
        total_observations=len(df)
    )

    # --------------------------------------------------------
    # Final protocol statement
    # --------------------------------------------------------

    print()
    print_separator()
    print("DEPLOYMENT PROTOCOL VERIFIED")
    print_separator()

    print(
        "No model training performed."
    )

    print(
        "No scaler fitting performed."
    )

    print(
        "No Dataset 2 statistics used for "
        "imputation or scaling."
    )

    print(
        "Feature order locked to 260 "
        "Dataset 1 training features."
    )

    print(
        f"Sequence length: "
        f"{SEQUENCE_LENGTH}"
    )

    print(
        f"Prediction threshold: "
        f"{THRESHOLD}"
    )

    print(
        "TOPSIS criteria: "
        "Accuracy, Precision, Recall, F1, "
        "Specificity, MCC, ROC-AUC"
    )

    print(
        "TOPSIS weights: Equal "
        f"({1 / len(METRIC_NAMES):.6f} each)"
    )

    print(
        f"TOPSIS refresh: Every "
        f"{REFRESH_INTERVAL} observations"
    )

    print(
        f"Rolling window: "
        f"{ROLLING_WINDOW_SIZE} complete sequences"
    )

    print_separator()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
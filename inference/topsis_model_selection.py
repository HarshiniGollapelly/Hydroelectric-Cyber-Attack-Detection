
# ============================================================
# DATASET-INDEPENDENT TOPSIS MODEL SELECTION
# ============================================================
#
# FOUR SAVED LSTM MODELS:
#   1. LSTM Baseline
#   2. LSTM + EO
#   3. LSTM + GRU
#   4. LSTM + GRU + EO
#
# USAGE:
#
# From project root:
#
# python inference\topsis_model_selection.py data\dataset2_100k.csv
#
# For another compatible dataset:
#
# python inference\topsis_model_selection.py data\new_dataset.csv
#
# ============================================================
# IMPORTANT:
#
# - No model retraining
# - No scaler refitting
# - No Dataset 2 statistics used for preprocessing
# - Uses Dataset 1 training medians
# - Uses Dataset 1 training scaler
# - Uses locked 260 LSTM features
# - Uses sequence length = 10
# - Calculates all 7 metrics automatically
# - TOPSIS uses calculated metrics
# - Dataset path is supplied at runtime
# ============================================================


from pathlib import Path
import sys
import pickle
import random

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


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT"
)

MODELS_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. GET DATASET FROM COMMAND LINE
# ============================================================

if len(sys.argv) < 2:

    print()
    print("=" * 75)
    print("ERROR: DATASET PATH NOT PROVIDED")
    print("=" * 75)

    print()
    print("Usage:")

    print(
        r"python inference\topsis_model_selection.py "
        r"data\dataset2_100k.csv"
    )

    print()

    sys.exit(1)


dataset_argument = Path(
    sys.argv[1]
)


# ============================================================
# 4. RESOLVE DATASET PATH
# ============================================================

if dataset_argument.is_absolute():

    DATA_PATH = dataset_argument

else:

    DATA_PATH = (
        PROJECT_ROOT /
        dataset_argument
    )


if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_PATH}"
    )


print("=" * 75)
print("DATASET-INDEPENDENT TOPSIS MODEL SELECTION")
print("=" * 75)

print(
    f"\nEvaluation dataset:\n{DATA_PATH}"
)


# ============================================================
# 5. CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 10

THRESHOLD = 0.50


# ============================================================
# 6. MODEL FILES
# ============================================================

MODEL_PATHS = {

    "LSTM Baseline":
        MODELS_DIR /
        "01_lstm_best.keras",

    "LSTM + EO":
        MODELS_DIR /
        "02_lstm_eo_best.keras",

    "LSTM + GRU":
        MODELS_DIR /
        "05_lstm_gru_best.keras",

    "LSTM + GRU + EO":
        MODELS_DIR /
        "06_lstm_gru_eo_best.keras",
}


# ============================================================
# 7. DEPLOYMENT ARTIFACTS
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
# 8. FIXED CATEGORICAL MAPPINGS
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


# ============================================================
# 9. DATASET 1 TRAINING MODES
# ============================================================

TRAINING_MODES = {

    "common[0].Md": 1,

    "common[0].Opt": 0,

    "common[0].Vr": 0,

    "common[0].SN": 0,
}


# ============================================================
# 10. LOAD FEATURE NAMES
# ============================================================

print()
print("=" * 75)
print("LOADING DEPLOYMENT ARTIFACTS")
print("=" * 75)


with open(
    FEATURE_NAMES_PATH,
    "rb"
) as f:

    feature_names = pickle.load(f)


with open(
    SCALER_PATH,
    "rb"
) as f:

    scaler = pickle.load(f)


with open(
    MEDIANS_PATH,
    "rb"
) as f:

    train_medians = pickle.load(f)


print(
    f"\nLocked features : "
    f"{len(feature_names)}"
)

print(
    f"Scaler features : "
    f"{scaler.n_features_in_}"
)

print(
    f"Training medians : "
    f"{len(train_medians)}"
)


if len(feature_names) != 260:

    raise ValueError(
        "The LSTM deployment artifact "
        "must contain exactly 260 features."
    )


if scaler.n_features_in_ != 260:

    raise ValueError(
        "The deployment scaler "
        "must contain exactly 260 features."
    )


# ============================================================
# 11. LOAD FOUR MODELS
# ============================================================

print()
print("=" * 75)
print("LOADING FOUR SAVED MODELS")
print("=" * 75)


models = {}


for model_name, model_path in MODEL_PATHS.items():

    if not model_path.exists():

        raise FileNotFoundError(
            f"\nModel not found:\n{model_path}"
        )


    print(
        f"\nLoading {model_name}..."
    )


    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )


    print(
        f"Input shape : "
        f"{model.input_shape}"
    )


    print(
        f"Output shape: "
        f"{model.output_shape}"
    )


    expected_shape = (
        None,
        SEQUENCE_LENGTH,
        260
    )


    if model.input_shape != expected_shape:

        raise ValueError(
            f"{model_name} has incorrect "
            f"input shape: {model.input_shape}"
        )


    models[
        model_name
    ] = model


print(
    "\nAll four models loaded successfully."
)


# ============================================================
# 12. LOAD USER-SPECIFIED DATASET
# ============================================================

print()
print("=" * 75)
print("LOADING EVALUATION DATASET")
print("=" * 75)


df = pd.read_csv(
    DATA_PATH
)


print(
    f"\nDataset shape: "
    f"{df.shape}"
)


# ============================================================
# 13. LABEL CHECK
# ============================================================
#
# TOPSIS requires the seven supervised metrics.
#
# Therefore the evaluation dataset MUST contain Label.
# ============================================================

if "Label" not in df.columns:

    raise ValueError(
        "\nThe supplied dataset does not contain "
        "a 'Label' column.\n\n"
        "Accuracy, Precision, Recall, F1, "
        "Specificity, MCC and ROC-AUC require "
        "ground-truth labels."
    )


# ============================================================
# 14. SEPARATE X AND y
# ============================================================

y = df[
    "Label"
].copy()


X = df.drop(
    columns=["Label"]
).copy()


print(
    f"Raw feature count: "
    f"{X.shape[1]}"
)


print(
    "\nLabel distribution:"
)


print(
    y.value_counts().sort_index()
)


# ============================================================
# 15. ALIGN TO EXACT 260 FEATURES
# ============================================================

print()
print("=" * 75)
print("ALIGNING TO LOCKED 260 FEATURES")
print("=" * 75)


missing_features = [

    column

    for column in feature_names

    if column not in X.columns
]


if missing_features:

    print(
        "\nMissing required features:"
    )


    for column in missing_features:

        print(
            f"  - {column}"
        )


    raise ValueError(
        "\nInput dataset is incompatible "
        "with the LSTM deployment pipeline."
    )


# IMPORTANT:
# Keep EXACT training feature order.
X = X[
    feature_names
].copy()


print(
    f"\nAligned shape: "
    f"{X.shape}"
)


# ============================================================
# 16. CATEGORICAL CONVERSION
# ============================================================

print()
print("=" * 75)
print("PROCESSING CATEGORICAL FEATURES")
print("=" * 75)


for column, mapping in (
    CATEGORY_MAPPINGS.items()
):

    if column not in X.columns:

        raise ValueError(
            f"Missing categorical "
            f"feature: {column}"
        )


    print(
        f"\nProcessing: {column}"
    )


    X[column] = X[
        column
    ].map(mapping)


    # Use Dataset 1 training mode
    # for missing/unmapped values.
    X[column] = X[
        column
    ].fillna(
        TRAINING_MODES[column]
    )


    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )


    print(
        "Values:",
        sorted(
            X[column]
            .dropna()
            .unique()
            .tolist()
        )
    )


# ============================================================
# 17. NUMERIC CONVERSION
# ============================================================

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)


# ============================================================
# 18. INFINITY HANDLING
# ============================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# 19. TRAINING-ONLY MEDIAN IMPUTATION
# ============================================================

missing_before = int(
    X.isnull()
    .sum()
    .sum()
)


print(
    f"\nMissing values before "
    f"imputation: {missing_before}"
)


for column in feature_names:

    if X[column].isnull().any():

        if column not in train_medians.index:

            raise ValueError(
                f"No Dataset 1 training "
                f"median available for: {column}"
            )


        X[column] = X[
            column
        ].fillna(
            train_medians[column]
        )


missing_after = int(
    X.isnull()
    .sum()
    .sum()
)


print(
    f"Missing values after "
    f"imputation: {missing_after}"
)


if missing_after != 0:

    raise ValueError(
        "Missing values remain after "
        "training-only imputation."
    )


# ============================================================
# 20. SCALE USING LOCKED TRAINING SCALER
# ============================================================

print()
print("=" * 75)
print("SCALING")
print("=" * 75)


# IMPORTANT:
# scaler was fitted ONLY on Dataset 1 training data.
X_scaled = scaler.transform(
    X
)


X_scaled = X_scaled.astype(
    np.float32
)


print(
    f"Scaled shape: "
    f"{X_scaled.shape}"
)


print(
    f"NaN count: "
    f"{np.isnan(X_scaled).sum()}"
)


print(
    f"Inf count: "
    f"{np.isinf(X_scaled).sum()}"
)


# ============================================================
# 21. CREATE SEQUENCES
# ============================================================

print()
print("=" * 75)
print("CREATING 10-TIMESTEP SEQUENCES")
print("=" * 75)


def create_sequences(
    X_data,
    y_data,
    sequence_length
):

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


    return (

        np.asarray(
            X_seq,
            dtype=np.float32
        ),

        np.asarray(
            y_seq,
            dtype=np.int32
        )
    )


X_seq, y_seq = create_sequences(

    X_scaled,

    y.to_numpy(),

    SEQUENCE_LENGTH
)


print(
    f"\nSequence shape: "
    f"{X_seq.shape}"
)


print(
    f"Sequence labels: "
    f"{y_seq.shape}"
)


expected_count = (
    len(df)
    -
    SEQUENCE_LENGTH
    +
    1
)


if len(X_seq) != expected_count:

    raise ValueError(
        "Unexpected number of sequences."
    )


# ============================================================
# 22. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.50
):

    predictions = (
        probabilities >= threshold
    ).astype(np.int32)


    # Confusion matrix:
    #
    # [[TN, FP],
    #  [FN, TP]]

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]
    ).ravel()


    accuracy = accuracy_score(

        y_true,

        predictions
    )


    precision = precision_score(

        y_true,

        predictions,

        zero_division=0
    )


    recall = recall_score(

        y_true,

        predictions,

        zero_division=0
    )


    f1 = f1_score(

        y_true,

        predictions,

        zero_division=0
    )


    if (tn + fp) > 0:

        specificity = (
            tn /
            (tn + fp)
        )

    else:

        specificity = 0.0


    mcc = matthews_corrcoef(

        y_true,

        predictions
    )


    if len(
        np.unique(y_true)
    ) == 2:

        roc_auc = roc_auc_score(

            y_true,

            probabilities
        )

    else:

        roc_auc = np.nan


    return {

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1":
            f1,

        "Specificity":
            specificity,

        "MCC":
            mcc,

        "ROC_AUC":
            roc_auc,

        "TN":
            int(tn),

        "FP":
            int(fp),

        "FN":
            int(fn),

        "TP":
            int(tp),
    }


# ============================================================
# 23. RUN FOUR MODELS
# ============================================================

print()
print("=" * 75)
print("RUNNING FOUR MODELS")
print("=" * 75)


model_results = {}

prediction_results = {}


for model_name, model in models.items():

    print(
        f"\nRunning: "
        f"{model_name}"
    )


    probabilities = model.predict(

        X_seq,

        batch_size=256,

        verbose=0
    ).reshape(-1)


    predictions = (

        probabilities
        >= THRESHOLD

    ).astype(
        np.int32
    )


    result = calculate_metrics(

        y_seq,

        probabilities,

        THRESHOLD
    )


    model_results[
        model_name
    ] = result


    prediction_results[
        model_name
    ] = {

        "probabilities":
            probabilities,

        "predictions":
            predictions,
    }


    print(
        f"  Accuracy    : "
        f"{result['Accuracy']:.6f}"
    )


    print(
        f"  Precision   : "
        f"{result['Precision']:.6f}"
    )


    print(
        f"  Recall      : "
        f"{result['Recall']:.6f}"
    )


    print(
        f"  F1          : "
        f"{result['F1']:.6f}"
    )


    print(
        f"  Specificity : "
        f"{result['Specificity']:.6f}"
    )


    print(
        f"  MCC         : "
        f"{result['MCC']:.6f}"
    )


    print(
        f"  ROC-AUC     : "
        f"{result['ROC_AUC']:.6f}"
    )


    print(
        f"  Confusion Matrix: "
        f"[[{result['TN']}, "
        f"{result['FP']}], "
        f"[{result['FN']}, "
        f"{result['TP']}]]"
    )


# ============================================================
# 24. TOPSIS CRITERIA
# ============================================================

criteria = [

    "Accuracy",

    "Precision",

    "Recall",

    "F1",

    "Specificity",

    "MCC",

    "ROC_AUC",
]


# ============================================================
# 25. BUILD DECISION MATRIX AUTOMATICALLY
# ============================================================

decision_rows = []


for model_name in models.keys():

    row = {

        "Model":
            model_name
    }


    for criterion in criteria:

        row[criterion] = (

            model_results[
                model_name
            ][criterion]
        )


    decision_rows.append(
        row
    )


decision_df = pd.DataFrame(
    decision_rows
)


print()
print("=" * 75)
print("TOPSIS DECISION MATRIX")
print("=" * 75)


print(
    decision_df.to_string(
        index=False,

        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# 26. VALIDATE METRICS
# ============================================================

if decision_df[
    criteria
].isnull().any().any():

    raise ValueError(
        "TOPSIS contains NaN metric values."
    )


# ============================================================
# 27. TOPSIS VECTOR NORMALIZATION
# ============================================================

matrix = decision_df[
    criteria
].to_numpy(
    dtype=float
)


denominator = np.sqrt(

    np.sum(

        matrix ** 2,

        axis=0
    )
)


if np.any(
    denominator == 0
):

    raise ValueError(
        "Zero denominator in "
        "TOPSIS normalization."
    )


normalized_matrix = (

    matrix /
    denominator
)


# ============================================================
# 28. EQUAL WEIGHTS
# ============================================================

weights = (

    np.ones(
        len(criteria)
    )
    /
    len(criteria)
)


# ============================================================
# 29. WEIGHTED NORMALIZED MATRIX
# ============================================================

weighted_matrix = (

    normalized_matrix
    *
    weights
)


# ============================================================
# 30. IDEAL BEST / IDEAL WORST
# ============================================================
#
# All seven criteria are benefit criteria.
# Higher value = better.
# ============================================================

ideal_best = np.max(

    weighted_matrix,

    axis=0
)


ideal_worst = np.min(

    weighted_matrix,

    axis=0
)


# ============================================================
# 31. DISTANCE FROM IDEAL BEST
# ============================================================

distance_best = np.sqrt(

    np.sum(

        (
            weighted_matrix
            -
            ideal_best
        ) ** 2,

        axis=1
    )
)


# ============================================================
# 32. DISTANCE FROM IDEAL WORST
# ============================================================

distance_worst = np.sqrt(

    np.sum(

        (
            weighted_matrix
            -
            ideal_worst
        ) ** 2,

        axis=1
    )
)


# ============================================================
# 33. TOPSIS CLOSENESS COEFFICIENT
# ============================================================

topsis_scores = (

    distance_worst
    /
    (
        distance_best
        +
        distance_worst
    )
)


# ============================================================
# 34. CREATE FINAL RANKING
# ============================================================

topsis_results = (
    decision_df.copy()
)


topsis_results[
    "Distance_to_Ideal_Best"
] = distance_best


topsis_results[
    "Distance_to_Ideal_Worst"
] = distance_worst


topsis_results[
    "TOPSIS_Score"
] = topsis_scores


topsis_results = (

    topsis_results

    .sort_values(

        by="TOPSIS_Score",

        ascending=False
    )

    .reset_index(
        drop=True
    )
)


topsis_results[
    "Rank"
] = np.arange(

    1,

    len(topsis_results) + 1
)


# ============================================================
# 35. DISPLAY FINAL RANKING
# ============================================================

display_columns = [

    "Rank",

    "Model",

    "Accuracy",

    "Precision",

    "Recall",

    "F1",

    "Specificity",

    "MCC",

    "ROC_AUC",

    "Distance_to_Ideal_Best",

    "Distance_to_Ideal_Worst",

    "TOPSIS_Score",
]


print()
print("=" * 75)
print("FINAL TOPSIS RANKING")
print("=" * 75)


print(

    topsis_results[
        display_columns
    ].to_string(

        index=False,

        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# 36. SELECT BEST MODEL
# ============================================================

selected_model = (

    topsis_results.iloc[
        0
    ]["Model"]
)


selected_score = (

    topsis_results.iloc[
        0
    ]["TOPSIS_Score"]
)


print()
print("=" * 75)
print("TOPSIS SELECTED MODEL")
print("=" * 75)


print(
    f"\nSelected Model : "
    f"{selected_model}"
)


print(
    f"TOPSIS Score   : "
    f"{selected_score:.6f}"
)


# ============================================================
# 37. DATASET-SPECIFIC OUTPUT NAMES
# ============================================================

dataset_stem = (
    DATA_PATH.stem
)


ranking_path = (

    OUTPUT_DIR
    /
    f"{dataset_stem}_topsis_ranking.csv"
)


metrics_path = (

    OUTPUT_DIR
    /
    f"{dataset_stem}_topsis_metrics.csv"
)


predictions_path = (

    OUTPUT_DIR
    /
    f"{dataset_stem}_topsis_predictions.csv"
)


# ============================================================
# 38. SAVE TOPSIS RANKING
# ============================================================

topsis_results[
    display_columns
].to_csv(

    ranking_path,

    index=False
)


# ============================================================
# 39. SAVE CALCULATED METRICS
# ============================================================

metrics_rows = []


for model_name in models.keys():

    metrics_rows.append({

        "Model":
            model_name,

        **model_results[
            model_name
        ]
    })


metrics_df = pd.DataFrame(
    metrics_rows
)


metrics_df.to_csv(

    metrics_path,

    index=False
)


# ============================================================
# 40. SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "True_Label":
        y_seq

})


for model_name in models.keys():

    safe_name = (

        model_name

        .replace(
            " + ",
            "_"
        )

        .replace(
            " ",
            "_"
        )
    )


    prediction_df[
        f"{safe_name}_Probability"
    ] = (

        prediction_results[
            model_name
        ]["probabilities"]
    )


    prediction_df[
        f"{safe_name}_Prediction"
    ] = (

        prediction_results[
            model_name
        ]["predictions"]
    )


prediction_df.to_csv(

    predictions_path,

    index=False
)


# ============================================================
# 41. FINAL STATUS
# ============================================================

print()
print("=" * 75)
print("OUTPUT FILES")
print("=" * 75)


print(
    f"\nTOPSIS ranking:"
    f"\n{ranking_path}"
)


print(
    f"\nCalculated metrics:"
    f"\n{metrics_path}"
)


print(
    f"\nPredictions:"
    f"\n{predictions_path}"
)


print()
print("=" * 75)
print("TOPSIS EXECUTION COMPLETED SUCCESSFULLY")
print("=" * 75)


print("\nVerification:")

print(
    "✓ Dataset supplied at runtime"
)

print(
    "✓ Four saved LSTM models used"
)

print(
    "✓ No model retraining"
)

print(
    "✓ No scaler refitting"
)

print(
    "✓ 260 locked LSTM features"
)

print(
    "✓ Sequence length = 10"
)

print(
    "✓ Dataset 1 training scaler used"
)

print(
    "✓ Dataset 1 training medians used"
)

print(
    "✓ Seven metrics calculated automatically"
)

print(
    "✓ TOPSIS calculated automatically"
)

print(
    "✓ Equal weights = 1/7"
)

print(
    f"✓ Selected model = "
    f"{selected_model}"
)


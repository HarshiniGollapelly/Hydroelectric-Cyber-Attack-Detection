


# ================================================================
# COMPLETE INTEGRATED DEPLOYMENT PIPELINE
# ================================================================
# Components:
#   1. Dataset 2 preprocessing
#   2. Four LSTM model inference
#   3. Seven evaluation metrics
#   4. TOPSIS model comparison
#   5. Existing SHAP feature importance
#   6. RAG cybersecurity recommendations
#
# IMPORTANT:
#   - No model training
#   - No scaler fitting
#   - No Dataset 2 statistics for preprocessing
#   - Sequence length = 10
#   - Features = 260
#   - Threshold = 0.50
#   - DDPG is NOT used
# ================================================================

from pathlib import Path
import pickle
import re
import warnings

import numpy as np
import pandas as pd

print("=" * 70)
print("COMPLETE LSTM CYBERSECURITY PIPELINE")
print("=" * 70)
print("Starting pipeline...")


# ================================================================
# 1. PROJECT CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT")

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

DATASET2_PATH = DATA_DIR / "dataset2_100k.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 10
THRESHOLD = 0.50


# ================================================================
# 2. MODEL CONFIGURATION
# ================================================================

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


# ================================================================
# 3. DEPLOYMENT ARTIFACTS
# ================================================================

FEATURE_NAMES_PATH = (
    MODELS_DIR / "lstm_feature_names_260.pkl"
)

SCALER_PATH = (
    MODELS_DIR / "scaler_lstm_260.pkl"
)

MEDIANS_PATH = (
    MODELS_DIR / "train_medians_lstm_260.pkl"
)


# ================================================================
# 4. EXISTING OUTPUT ARTIFACTS
# ================================================================

EXISTING_TOPSIS_PATH = (
    OUTPUT_DIR / "dataset2_topsis_ranking.csv"
)

SHAP_TOP20_PATH = (
    OUTPUT_DIR / "shap_top20_features.csv"
)

RAG_KB_PATH = (
    DATA_DIR / "rag_knowledge_base.csv"
)


# ================================================================
# 5. IMPORT TENSORFLOW
# ================================================================

print("\nLoading TensorFlow...")

import tensorflow as tf

print("TensorFlow version:", tf.__version__)


# ================================================================
# 6. IMPORT SKLEARN
# ================================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)


# ================================================================
# 7. CATEGORICAL MAPPINGS
# ================================================================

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


# ================================================================
# 8. TRAINING CATEGORICAL MODES
# ================================================================

TRAINING_CATEGORY_MODES = {
    "common[0].Md": 1,
    "common[0].Opt": 0,
    "common[0].Vr": 0,
    "common[0].SN": 0,
}


# ================================================================
# 9. LOAD DEPLOYMENT ARTIFACTS
# ================================================================

def load_deployment_artifacts():

    print("\n" + "=" * 70)
    print("LOADING DEPLOYMENT ARTIFACTS")
    print("=" * 70)

    for path in [
        FEATURE_NAMES_PATH,
        SCALER_PATH,
        MEDIANS_PATH,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found:\n{path}"
            )

    with open(FEATURE_NAMES_PATH, "rb") as f:
        feature_names = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    with open(MEDIANS_PATH, "rb") as f:
        train_medians = pickle.load(f)

    print("Feature artifact :", FEATURE_NAMES_PATH.name)
    print("Scaler artifact  :", SCALER_PATH.name)
    print("Median artifact  :", MEDIANS_PATH.name)

    print("Feature count    :", len(feature_names))

    if len(feature_names) != 260:
        raise ValueError(
            f"Expected 260 features, found {len(feature_names)}"
        )

    print("Deployment artifacts loaded successfully.")

    return (
        feature_names,
        scaler,
        train_medians,
    )


# ================================================================
# 10. LOAD FOUR MODELS
# ================================================================

def load_models():

    print("\n" + "=" * 70)
    print("LOADING FOUR LSTM MODELS")
    print("=" * 70)

    models = {}

    for model_name, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found:\n{model_path}"
            )

        print(f"\nLoading: {model_name}")
        print("Path   :", model_path)

        model = tf.keras.models.load_model(
            model_path,
            compile=False,
        )

        print("Input  :", model.input_shape)
        print("Output :", model.output_shape)
        print("Params :", model.count_params())

        if model.input_shape[1:] != (
            SEQUENCE_LENGTH,
            260,
        ):
            raise ValueError(
                f"{model_name} expects "
                f"{model.input_shape}, "
                f"but deployment requires "
                f"(None, {SEQUENCE_LENGTH}, 260)"
            )

        models[model_name] = model

    print("\nAll four models loaded successfully.")

    return models


# ================================================================
# 11. LOAD DATASET 2
# ================================================================

def load_dataset2():

    print("\n" + "=" * 70)
    print("LOADING DATASET 2")
    print("=" * 70)

    if not DATASET2_PATH.exists():
        raise FileNotFoundError(
            f"Dataset 2 not found:\n{DATASET2_PATH}"
        )

    df = pd.read_csv(DATASET2_PATH)

    print("Dataset path :", DATASET2_PATH)
    print("Dataset shape:", df.shape)

    if "Label" not in df.columns:
        raise ValueError(
            "Dataset 2 must contain a Label column."
        )

    return df


# ================================================================
# 12. PREPROCESS DATASET 2
# ================================================================

def preprocess_dataset2(
    df,
    feature_names,
    scaler,
    train_medians,
):

    print("\n" + "=" * 70)
    print("DATASET 2 PREPROCESSING")
    print("=" * 70)

    y = df["Label"].copy()

    X = df.drop(
        columns=["Label"],
        errors="ignore",
    ).copy()

    # ------------------------------------------------------------
    # EXACT FEATURE ALIGNMENT
    # ------------------------------------------------------------

    missing_features = [
        col
        for col in feature_names
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError(
            "Dataset 2 is missing required training features:\n"
            + "\n".join(missing_features)
        )

    # Ignore 464 extra Dataset 2 columns.
    X = X[feature_names].copy()

    print("Aligned feature shape:", X.shape)

    # ------------------------------------------------------------
    # CATEGORICAL CONVERSION
    # ------------------------------------------------------------

    for col, mapping in CATEGORY_MAPPINGS.items():

        if col not in X.columns:
            continue

        X[col] = X[col].map(mapping)

        X[col] = X[col].fillna(
            TRAINING_CATEGORY_MODES[col]
        )

    # ------------------------------------------------------------
    # NUMERIC CONVERSION
    # ------------------------------------------------------------

    for col in X.columns:

        if X[col].dtype == object:

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce",
            )

    # ------------------------------------------------------------
    # INFINITY → NaN
    # ------------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    missing_before = int(
        X.isnull().sum().sum()
    )

    print(
        "Missing values before imputation:",
        missing_before,
    )

    # ------------------------------------------------------------
    # TRAINING-ONLY MEDIAN IMPUTATION
    # ------------------------------------------------------------

    for col in X.columns:

        if X[col].isnull().any():

            if col in train_medians.index:

                X[col] = X[col].fillna(
                    train_medians[col]
                )

            else:

                raise ValueError(
                    f"No training median available for: {col}"
                )

    missing_after = int(
        X.isnull().sum().sum()
    )

    if missing_after != 0:
        raise ValueError(
            f"Missing values remain: {missing_after}"
        )

    # ------------------------------------------------------------
    # FINAL NUMERIC CHECK
    # ------------------------------------------------------------

    X = X.astype(np.float32)

    if np.isinf(X.to_numpy()).any():
        raise ValueError(
            "Infinite values remain after preprocessing."
        )

    print(
        "Missing values after imputation :",
        missing_after,
    )

    print(
        "Final aligned shape              :",
        X.shape,
    )

    # ------------------------------------------------------------
    # TRAINING-ONLY SCALER
    # ------------------------------------------------------------

    print("\nApplying training-only StandardScaler...")

    X_scaled = scaler.transform(X)

    X_scaled = X_scaled.astype(
        np.float32
    )

    print(
        "Scaled shape:",
        X_scaled.shape,
    )

    print(
        "Scaled NaN:",
        np.isnan(X_scaled).sum(),
    )

    print(
        "Scaled Inf:",
        np.isinf(X_scaled).sum(),
    )

    return (
        X_scaled,
        y.to_numpy(dtype=np.int32),
    )


# ================================================================
# 13. CREATE SEQUENCES
# ================================================================

def create_sequences(
    X,
    y,
    sequence_length=10,
):

    print("\n" + "=" * 70)
    print("CREATING 10-TIMESTEP SEQUENCES")
    print("=" * 70)

    X_seq = []

    y_seq = []

    for i in range(
        sequence_length - 1,
        len(X),
    ):

        X_seq.append(
            X[
                i - sequence_length + 1:
                i + 1
            ]
        )

        y_seq.append(
            y[i]
        )

    X_seq = np.asarray(
        X_seq,
        dtype=np.float32,
    )

    y_seq = np.asarray(
        y_seq,
        dtype=np.int32,
    )

    print("Sequence length :", sequence_length)
    print("Sequence shape  :", X_seq.shape)
    print("Label shape     :", y_seq.shape)

    print("\nSequence label distribution:")

    print(
        pd.Series(y_seq).value_counts().sort_index()
    )

    return X_seq, y_seq


# ================================================================
# 14. FOUR-MODEL INFERENCE
# ================================================================

def run_inference(
    models,
    X_seq,
):

    print("\n" + "=" * 70)
    print("RUNNING FOUR-MODEL INFERENCE")
    print("=" * 70)

    probabilities = {}

    predictions = {}

    for model_name, model in models.items():

        print(
            f"\nRunning inference: {model_name}"
        )

        prob = model.predict(
            X_seq,
            verbose=0,
            batch_size=256,
        )

        prob = np.asarray(
            prob
        ).reshape(-1)

        pred = (
            prob >= THRESHOLD
        ).astype(np.int32)

        probabilities[model_name] = prob
        predictions[model_name] = pred

        print(
            "Probability range:",
            f"{prob.min():.6f} - {prob.max():.6f}",
        )

        print(
            "Predicted Normal:",
            int((pred == 0).sum()),
        )

        print(
            "Predicted Attack:",
            int((pred == 1).sum()),
        )

    print("\nAll four models completed inference.")

    return (
        probabilities,
        predictions,
    )


# ================================================================
# 15. CALCULATE SEVEN METRICS
# ================================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob,
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    mcc = matthews_corrcoef(
        y_true,
        y_pred,
    )

    if len(np.unique(y_true)) == 2:

        roc_auc = roc_auc_score(
            y_true,
            y_prob,
        )

    else:

        roc_auc = np.nan

    return {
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
    }


# ================================================================
# 16. EVALUATE ALL FOUR MODELS
# ================================================================

def evaluate_models(
    y_true,
    probabilities,
    predictions,
):

    print("\n" + "=" * 70)
    print("SEVEN-METRIC MODEL EVALUATION")
    print("=" * 70)

    results = []

    for model_name in MODEL_PATHS.keys():

        metrics = calculate_metrics(
            y_true,
            predictions[model_name],
            probabilities[model_name],
        )

        row = {
            "Model": model_name,
            **metrics,
        }

        results.append(row)

        print("\n" + model_name)
        print("-" * 50)

        print(
            f"Accuracy    : {metrics['Accuracy']:.6f}"
        )

        print(
            f"Precision   : {metrics['Precision']:.6f}"
        )

        print(
            f"Recall      : {metrics['Recall']:.6f}"
        )

        print(
            f"F1          : {metrics['F1']:.6f}"
        )

        print(
            f"Specificity : {metrics['Specificity']:.6f}"
        )

        print(
            f"MCC         : {metrics['MCC']:.6f}"
        )

        print(
            f"ROC-AUC     : {metrics['ROC-AUC']:.6f}"
        )

        print(
            f"Confusion Matrix: "
            f"[[{metrics['TN']}, {metrics['FP']}], "
            f"[{metrics['FN']}, {metrics['TP']}]]"
        )

    metrics_df = pd.DataFrame(results)

    return metrics_df


# ================================================================
# 17. TOPSIS
# ================================================================

TOPSIS_CRITERIA = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Specificity",
    "MCC",
    "ROC-AUC",
]


def calculate_topsis(
    metrics_df,
):

    print("\n" + "=" * 70)
    print("TOPSIS MODEL SELECTION")
    print("=" * 70)

    data = metrics_df[
        TOPSIS_CRITERIA
    ].astype(float).to_numpy()

    # ------------------------------------------------------------
    # VECTOR NORMALIZATION
    # ------------------------------------------------------------

    denominators = np.sqrt(
        np.sum(
            data ** 2,
            axis=0,
        )
    )

    normalized = np.zeros_like(
        data,
        dtype=float,
    )

    for j in range(
        data.shape[1]
    ):

        if denominators[j] != 0:

            normalized[:, j] = (
                data[:, j]
                / denominators[j]
            )

        else:

            normalized[:, j] = 0.0

    # ------------------------------------------------------------
    # EQUAL WEIGHTS
    # ------------------------------------------------------------

    weights = np.ones(
        len(TOPSIS_CRITERIA)
    ) / len(TOPSIS_CRITERIA)

    weighted = (
        normalized
        * weights
    )

    # All seven criteria are benefit criteria.
    ideal_best = np.max(
        weighted,
        axis=0,
    )

    ideal_worst = np.min(
        weighted,
        axis=0,
    )

    distance_best = np.sqrt(
        np.sum(
            (
                weighted
                - ideal_best
            ) ** 2,
            axis=1,
        )
    )

    distance_worst = np.sqrt(
        np.sum(
            (
                weighted
                - ideal_worst
            ) ** 2,
            axis=1,
        )
    )

    denominator = (
        distance_best
        + distance_worst
    )

    closeness = np.divide(
        distance_worst,
        denominator,
        out=np.zeros_like(
            distance_worst
        ),
        where=denominator != 0,
    )

    result = metrics_df[
        ["Model"]
    ].copy()

    result["TOPSIS Score"] = closeness

    result = result.sort_values(
        "TOPSIS Score",
        ascending=False,
    ).reset_index(
        drop=True
    )

    result["Rank"] = (
        np.arange(
            len(result)
        ) + 1
    )

    result = result[
        [
            "Rank",
            "Model",
            "TOPSIS Score",
        ]
    ]

    print("\nTOPSIS Ranking:")

    for _, row in result.iterrows():

        print(
            f"{int(row['Rank'])}. "
            f"{row['Model']} : "
            f"{row['TOPSIS Score']:.6f}"
        )

    return result


# ================================================================
# 18. LOAD EXISTING TOPSIS RESULT
# ================================================================

def load_existing_topsis():

    print("\n" + "=" * 70)
    print("CHECKING EXISTING TOPSIS ARTIFACT")
    print("=" * 70)

    if not EXISTING_TOPSIS_PATH.exists():

        print(
            "Existing TOPSIS file not found."
        )

        return None

    try:

        existing = pd.read_csv(
            EXISTING_TOPSIS_PATH
        )

        print(
            "Existing TOPSIS artifact found:"
        )

        print(
            EXISTING_TOPSIS_PATH
        )

        print(
            existing.to_string(
                index=False
            )
        )

        return existing

    except Exception as exc:

        print(
            "Could not read existing TOPSIS artifact:",
            exc,
        )

        return None


# ================================================================
# 19. LOAD EXISTING SHAP RESULTS
# ================================================================

def load_shap_features():

    print("\n" + "=" * 70)
    print("LOADING EXISTING SHAP RESULTS")
    print("=" * 70)

    if not SHAP_TOP20_PATH.exists():

        print(
            "SHAP top-20 file not found."
        )

        return []

    shap_df = pd.read_csv(
        SHAP_TOP20_PATH
    )

    print(
        "SHAP file:",
        SHAP_TOP20_PATH
    )

    print(
        "SHAP rows:",
        len(shap_df)
    )

    # Try to identify the feature-name column.
    feature_column = None

    for candidate in [
        "feature",
        "Feature",
        "feature_name",
        "Feature Name",
    ]:

        if candidate in shap_df.columns:

            feature_column = candidate
            break

    if feature_column is None:

        # Fall back to first column.
        feature_column = shap_df.columns[0]

    features = (
        shap_df[feature_column]
        .astype(str)
        .tolist()
    )

    print("\nTop SHAP features:")

    for i, feature in enumerate(
        features[:20],
        start=1,
    ):

        print(
            f"{i:2d}. {feature}"
        )

    return features


# ================================================================
# 20. LOAD RAG KNOWLEDGE BASE
# ================================================================

def load_rag_kb():

    print("\n" + "=" * 70)
    print("LOADING RAG KNOWLEDGE BASE")
    print("=" * 70)

    if not RAG_KB_PATH.exists():

        raise FileNotFoundError(
            f"RAG knowledge base not found:\n"
            f"{RAG_KB_PATH}"
        )

    kb = pd.read_csv(
        RAG_KB_PATH
    )

    required_columns = [
        "category",
        "keyword",
        "condition",
        "description",
        "recommendation",
        "severity",
    ]

    missing = [
        col
        for col in required_columns
        if col not in kb.columns
    ]

    if missing:

        raise ValueError(
            "RAG KB missing columns: "
            + str(missing)
        )

    print(
        "Knowledge base loaded successfully."
    )

    print(
        "Knowledge-base rows:",
        len(kb),
    )

    print(
        "Knowledge-base columns:",
        list(kb.columns),
    )

    return kb


# ================================================================
# 21. TEXT NORMALIZATION
# ================================================================

def normalize_text(value):

    if pd.isna(value):

        return ""

    text = str(
        value
    ).strip().lower()

    text = text.replace(
        "_",
        " ",
    )

    text = text.replace(
        "-",
        " ",
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


# ================================================================
# 22. RAG RETRIEVAL
# ================================================================

def retrieve_rag_knowledge(
    kb,
    shap_features,
    top_k=5,
):

    print("\n" + "=" * 70)
    print("RAG KNOWLEDGE RETRIEVAL")
    print("=" * 70)

    if len(shap_features) == 0:

        print(
            "No SHAP features available."
        )

        return pd.DataFrame()

    records = []

    for feature in shap_features:

        feature_text = normalize_text(
            feature
        )

        # Remove array indices for matching.
        feature_tokens = set(
            re.findall(
                r"[a-z0-9]+",
                feature_text,
            )
        )

        best_score = 0
        best_rows = []

        for _, row in kb.iterrows():

            keyword = normalize_text(
                row["keyword"]
            )

            if not keyword:
                continue

            keyword_text = keyword

            # Exact keyword containment.
            exact_score = 0

            if (
                keyword_text
                in feature_text
            ):

                exact_score = 80

            # Token overlap.
            keyword_tokens = set(
                re.findall(
                    r"[a-z0-9]+",
                    keyword_text,
                )
            )

            overlap = (
                feature_tokens
                & keyword_tokens
            )

            overlap_score = (
                len(overlap) * 20
            )

            score = max(
                exact_score,
                overlap_score,
            )

            if score > best_score:

                best_score = score
                best_rows = [row]

            elif (
                score > 0
                and score == best_score
            ):

                best_rows.append(row)

        for row in best_rows:

            records.append(
                {
                    "feature": feature,
                    "category": row["category"],
                    "keyword": row["keyword"],
                    "condition": row["condition"],
                    "description": row["description"],
                    "recommendation": row["recommendation"],
                    "severity": row["severity"],
                    "score": best_score,
                }
            )

    if not records:

        print(
            "No matching RAG knowledge found."
        )

        return pd.DataFrame()

    retrieved = pd.DataFrame(
        records
    )

    retrieved = (
        retrieved
        .sort_values(
            "score",
            ascending=False,
        )
        .drop_duplicates(
            subset=[
                "keyword",
                "condition",
            ]
        )
        .head(top_k)
        .reset_index(
            drop=True
        )
    )

    print(
        "\nRetrieved knowledge:"
    )

    for i, row in retrieved.iterrows():

        print(
            f"{i + 1}. "
            f"{row['category']} / "
            f"{row['keyword']} / "
            f"{row['condition']} / "
            f"{row['severity']} / "
            f"Score {row['score']:.2f}"
        )

    return retrieved


# ================================================================
# 23. DETERMINE SEVERITY
# ================================================================

def determine_severity(
    prediction,
    retrieved,
):

    # Normal prediction.
    if prediction == 0:

        return "Low"

    # Attack prediction.
    if retrieved.empty:

        return "Medium"

    severities = (
        retrieved["severity"]
        .astype(str)
        .str.lower()
        .tolist()
    )

    if "high" in severities:

        return "High"

    return "Medium"


# ================================================================
# 24. GENERATE RECOMMENDATIONS
# ================================================================

def generate_recommendations(
    prediction,
    retrieved,
):

    recommendations = []

    if prediction == 0:

        status = (
            "No attack indication from the "
            "selected model at the configured "
            "classification threshold."
        )

    else:

        status = (
            "Potential cyberattack indication "
            "detected by the selected model. "
            "Investigate the associated "
            "electrical and operational evidence."
        )

    if not retrieved.empty:

        recommendations = (
            retrieved[
                "recommendation"
            ]
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

    return (
        status,
        recommendations,
    )


# ================================================================
# 25. SELECT MODEL
# ================================================================

def select_model(
    topsis_ranking,
):

    if topsis_ranking.empty:

        return "LSTM + EO"

    selected = (
        topsis_ranking.iloc[0]["Model"]
    )

    return str(
        selected
    )


# ================================================================
# 26. SAVE PIPELINE OUTPUTS
# ================================================================

def save_outputs(
    metrics_df,
    topsis_ranking,
    probabilities,
    predictions,
    shap_features,
    retrieved,
    selected_model,
    selected_probability,
    selected_prediction,
    severity,
    recommendations,
):

    print("\n" + "=" * 70)
    print("SAVING PIPELINE OUTPUTS")
    print("=" * 70)

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    metrics_path = (
        OUTPUT_DIR
        / "complete_pipeline_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    # ------------------------------------------------------------
    # TOPSIS
    # ------------------------------------------------------------

    topsis_path = (
        OUTPUT_DIR
        / "complete_pipeline_topsis.csv"
    )

    topsis_ranking.to_csv(
        topsis_path,
        index=False,
    )

    # ------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------

    prediction_data = {}

    for model_name in MODEL_PATHS.keys():

        prediction_data[
            f"{model_name}_Probability"
        ] = probabilities[model_name]

        prediction_data[
            f"{model_name}_Prediction"
        ] = predictions[model_name]

    prediction_df = pd.DataFrame(
        prediction_data
    )

    prediction_path = (
        OUTPUT_DIR
        / "complete_pipeline_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
    )

    # ------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------

    shap_path = (
        OUTPUT_DIR
        / "complete_pipeline_shap_features.csv"
    )

    pd.DataFrame(
        {
            "Rank": np.arange(
                len(shap_features)
            ) + 1,
            "Feature": shap_features,
        }
    ).to_csv(
        shap_path,
        index=False,
    )

    # ------------------------------------------------------------
    # RAG evidence
    # ------------------------------------------------------------

    rag_path = (
        OUTPUT_DIR
        / "complete_pipeline_rag_evidence.csv"
    )

    if not retrieved.empty:

        retrieved.to_csv(
            rag_path,
            index=False,
        )

    else:

        pd.DataFrame(
            columns=[
                "feature",
                "category",
                "keyword",
                "condition",
                "description",
                "recommendation",
                "severity",
                "score",
            ]
        ).to_csv(
            rag_path,
            index=False,
        )

    # ------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------

    summary_path = (
        OUTPUT_DIR
        / "complete_pipeline_summary.csv"
    )

    summary = pd.DataFrame(
        [
            {
                "Selected Model": selected_model,
                "Probability": selected_probability,
                "Threshold": THRESHOLD,
                "Prediction": selected_prediction,
                "Classification": (
                    "Attack"
                    if selected_prediction == 1
                    else "Normal"
                ),
                "Severity": severity,
                "Recommendations": " | ".join(
                    recommendations
                ),
            }
        ]
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        "Saved:",
        metrics_path.name,
    )

    print(
        "Saved:",
        topsis_path.name,
    )

    print(
        "Saved:",
        prediction_path.name,
    )

    print(
        "Saved:",
        shap_path.name,
    )

    print(
        "Saved:",
        rag_path.name,
    )

    print(
        "Saved:",
        summary_path.name,
    )


# ================================================================
# 27. FINAL REPORT
# ================================================================

def display_final_report(
    metrics_df,
    topsis_ranking,
    selected_model,
    selected_probability,
    selected_prediction,
    severity,
    shap_features,
    retrieved,
    recommendations,
):

    print("\n\n")
    print("=" * 70)
    print("FINAL COMPLETE CYBERSECURITY PIPELINE REPORT")
    print("=" * 70)

    # ------------------------------------------------------------
    # MODEL COMPARISON
    # ------------------------------------------------------------

    print("\nSEVEN-METRIC MODEL COMPARISON")
    print("-" * 70)

    display_columns = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
        "MCC",
        "ROC-AUC",
    ]

    print(
        metrics_df[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # ------------------------------------------------------------
    # TOPSIS
    # ------------------------------------------------------------

    print("\nTOPSIS RANKING")
    print("-" * 70)

    print(
        topsis_ranking.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # ------------------------------------------------------------
    # SELECTED MODEL
    # ------------------------------------------------------------

    classification = (
        "Attack"
        if selected_prediction == 1
        else "Normal"
    )

    print("\nSELECTED MODEL RESULT")
    print("-" * 70)

    print(
        "Selected model :",
        selected_model,
    )

    print(
        "Probability    :",
        f"{selected_probability:.6f}",
    )

    print(
        "Threshold      :",
        f"{THRESHOLD:.2f}",
    )

    print(
        "Prediction     :",
        selected_prediction,
    )

    print(
        "Classification  :",
        classification,
    )

    print(
        "Severity       :",
        severity,
    )

    # ------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------

    print("\nSHAP EVIDENCE")
    print("-" * 70)

    for i, feature in enumerate(
        shap_features[:10],
        start=1,
    ):

        print(
            f"{i:2d}. {feature}"
        )

    # ------------------------------------------------------------
    # RAG
    # ------------------------------------------------------------

    print("\nRAG RETRIEVED KNOWLEDGE")
    print("-" * 70)

    if retrieved.empty:

        print(
            "No matching knowledge retrieved."
        )

    else:

        for i, row in retrieved.iterrows():

            print(
                f"{i + 1}. "
                f"{row['category']} / "
                f"{row['keyword']} / "
                f"{row['condition']} / "
                f"{row['severity']}"
            )

    # ------------------------------------------------------------
    # RECOMMENDATIONS
    # ------------------------------------------------------------

    print("\nRECOMMENDATIONS")
    print("-" * 70)

    if recommendations:

        for i, recommendation in enumerate(
            recommendations,
            start=1,
        ):

            print(
                f"{i}. {recommendation}"
            )

    else:

        print(
            "No specific recommendation generated."
        )

    # ------------------------------------------------------------
    # FINAL STATUS
    # ------------------------------------------------------------

    print("\nPIPELINE STATUS")
    print("-" * 70)

    print(
        "Dataset 2 processed successfully."
    )

    print(
        "Four LSTM models evaluated successfully."
    )

    print(
        "Seven evaluation metrics calculated."
    )

    print(
        "TOPSIS model comparison completed."
    )

    print(
        "Existing SHAP evidence loaded."
    )

    print(
        "RAG knowledge retrieval completed."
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
        "Sequence length:",
        SEQUENCE_LENGTH,
    )

    print(
        "Feature count:",
        260,
    )

    print(
        "Threshold:",
        THRESHOLD,
    )

    print("=" * 70)
    print("COMPLETE PIPELINE EXECUTION FINISHED")
    print("=" * 70)


# ================================================================
# 28. MAIN PIPELINE
# ================================================================

def main():

    print("\nMAIN PIPELINE STARTED.")

    # ------------------------------------------------------------
    # A. Load artifacts
    # ------------------------------------------------------------

    (
        feature_names,
        scaler,
        train_medians,
    ) = load_deployment_artifacts()

    # ------------------------------------------------------------
    # B. Load models
    # ------------------------------------------------------------

    models = load_models()

    # ------------------------------------------------------------
    # C. Load Dataset 2
    # ------------------------------------------------------------

    df = load_dataset2()

    # ------------------------------------------------------------
    # D. Preprocess Dataset 2
    # ------------------------------------------------------------

    (
        X_scaled,
        y,
    ) = preprocess_dataset2(
        df,
        feature_names,
        scaler,
        train_medians,
    )

    # ------------------------------------------------------------
    # E. Create sequences
    # ------------------------------------------------------------

    (
        X_seq,
        y_seq,
    ) = create_sequences(
        X_scaled,
        y,
        SEQUENCE_LENGTH,
    )

    # ------------------------------------------------------------
    # F. Run all four models
    # ------------------------------------------------------------

    (
        probabilities,
        predictions,
    ) = run_inference(
        models,
        X_seq,
    )

    # ------------------------------------------------------------
    # G. Evaluate models
    # ------------------------------------------------------------

    metrics_df = evaluate_models(
        y_seq,
        probabilities,
        predictions,
    )

    # ------------------------------------------------------------
    # H. Calculate TOPSIS
    # ------------------------------------------------------------

    topsis_ranking = calculate_topsis(
        metrics_df
    )

    # ------------------------------------------------------------
    # I. Load existing TOPSIS for reference
    # ------------------------------------------------------------

    existing_topsis = (
        load_existing_topsis()
    )

    # ------------------------------------------------------------
    # J. Load existing SHAP
    # ------------------------------------------------------------

    shap_features = (
        load_shap_features()
    )

    # ------------------------------------------------------------
    # K. Load RAG
    # ------------------------------------------------------------

    kb = load_rag_kb()

    # ------------------------------------------------------------
    # L. Select model from current TOPSIS
    # ------------------------------------------------------------

    selected_model = select_model(
        topsis_ranking
    )

    print(
        "\nCurrent TOPSIS-selected model:",
        selected_model,
    )

    # ------------------------------------------------------------
    # M. Latest sequence inference
    # ------------------------------------------------------------

    selected_probability = float(
        probabilities[
            selected_model
        ][-1]
    )

    selected_prediction = int(
        predictions[
            selected_model
        ][-1]
    )

    print(
        "\nLatest selected-model probability:",
        f"{selected_probability:.6f}",
    )

    print(
        "Latest selected-model prediction:",
        selected_prediction,
    )

    # ------------------------------------------------------------
    # N. RAG retrieval using SHAP evidence
    # ------------------------------------------------------------

    retrieved = retrieve_rag_knowledge(
        kb,
        shap_features,
        top_k=5,
    )

    # ------------------------------------------------------------
    # O. Severity
    # ------------------------------------------------------------

    severity = determine_severity(
        selected_prediction,
        retrieved,
    )

    # ------------------------------------------------------------
    # P. Recommendations
    # ------------------------------------------------------------

    (
        status,
        recommendations,
    ) = generate_recommendations(
        selected_prediction,
        retrieved,
    )

    print(
        "\nRAG status:",
        status,
    )

    # ------------------------------------------------------------
    # Q. Save outputs
    # ------------------------------------------------------------

    save_outputs(
        metrics_df=metrics_df,
        topsis_ranking=topsis_ranking,
        probabilities=probabilities,
        predictions=predictions,
        shap_features=shap_features,
        retrieved=retrieved,
        selected_model=selected_model,
        selected_probability=selected_probability,
        selected_prediction=selected_prediction,
        severity=severity,
        recommendations=recommendations,
    )

    # ------------------------------------------------------------
    # R. Final report
    # ------------------------------------------------------------

    display_final_report(
        metrics_df=metrics_df,
        topsis_ranking=topsis_ranking,
        selected_model=selected_model,
        selected_probability=selected_probability,
        selected_prediction=selected_prediction,
        severity=severity,
        shap_features=shap_features,
        retrieved=retrieved,
        recommendations=recommendations,
    )


# ================================================================
# 29. PROGRAM ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()
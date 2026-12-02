# ============================================================
# CSV-SPECIFIC SHAP SERVICE
# ============================================================

import sys
from pathlib import Path

# ------------------------------------------------------------
# FIX PROJECT ROOT IMPORT PATH
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import pandas as pd
import shap
import tensorflow as tf


from backend.preprocessing import PreprocessingService


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------

SEQUENCE_LENGTH = 10
FEATURE_COUNT = 260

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
# SHAP SERVICE
# ============================================================

class SHAPService:

    def __init__(self, csv_path):

        self.csv_path = Path(csv_path)

        if not self.csv_path.is_absolute():
            self.csv_path = (
                PROJECT_ROOT /
                self.csv_path
            )

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"CSV not found: {self.csv_path}"
            )

        self.stem = self.csv_path.stem

        self.preprocessing_service = (
            PreprocessingService()
        )

    # --------------------------------------------------------
    # LOAD CSV WITH ONLY LOCKED FEATURES
    # --------------------------------------------------------

    def load_csv(self):

        print("=" * 70)
        print("CSV-SPECIFIC SHAP EXPLAINABILITY")
        print("=" * 70)

        print(
            f"\nInput CSV:\n{self.csv_path}"
        )

        # Read only header
        header = pd.read_csv(
            self.csv_path,
            nrows=0
        )

        columns = header.columns.tolist()

        if "Label" not in columns:
            raise ValueError(
                "CSV must contain Label "
                "for this evaluation."
            )

        locked_features = (
            self.preprocessing_service.feature_names
        )

        missing = [
            f for f in locked_features
            if f not in columns
        ]

        if missing:
            raise ValueError(
                "Missing required features:\n"
                + "\n".join(missing[:20])
            )

        # CRITICAL:
        # Read only 260 features + Label
        required = (
            locked_features +
            ["Label"]
        )

        df = pd.read_csv(
            self.csv_path,
            usecols=required,
            low_memory=False
        )

        print(
            f"Original columns : {len(columns)}"
        )

        print(
            f"Loaded columns   : {len(required)}"
        )

        print(
            f"Loaded shape     : {df.shape}"
        )

        return df

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    def preprocess(self, df):

        print(
            "\nApplying locked preprocessing..."
        )

        preprocessed = (
            self.preprocessing_service.preprocess(
                df
            )
        )

        X_sequences = preprocessed[
            "sequences"
        ]

        y = pd.to_numeric(
            df["Label"],
            errors="coerce"
        ).astype(np.int32).to_numpy()

        y_sequences = y[
            SEQUENCE_LENGTH - 1:
        ]

        if X_sequences.shape[1:] != (
            SEQUENCE_LENGTH,
            FEATURE_COUNT
        ):

            raise ValueError(
                "Unexpected sequence shape: "
                f"{X_sequences.shape}"
            )

        if len(X_sequences) != len(y_sequences):

            raise ValueError(
                "Sequence/label mismatch."
            )

        if not np.isfinite(
            X_sequences
        ).all():

            raise ValueError(
                "Sequences contain NaN/Inf."
            )

        print(
            f"Sequence shape : "
            f"{X_sequences.shape}"
        )

        return X_sequences, y_sequences

    # --------------------------------------------------------
    # READ THIS CSV'S TOPSIS WINNER
    # --------------------------------------------------------

    def get_selected_model(self):

        topsis_path = (
            OUTPUT_DIR /
            f"{self.stem}_topsis.csv"
        )

        if not topsis_path.exists():

            raise FileNotFoundError(
                "\nCSV-specific TOPSIS result "
                "was not found:\n"
                f"{topsis_path}\n\n"
                "Run CSV TOPSIS first:\n"
                f"python -u -m "
                f"backend.csv_topsis_service "
                f"{self.csv_path}"
            )

        topsis_df = pd.read_csv(
            topsis_path
        )

        required_columns = [
            "Model",
            "TOPSIS Score",
            "Rank",
        ]

        missing = [
            c for c in required_columns
            if c not in topsis_df.columns
        ]

        if missing:
            raise ValueError(
                "TOPSIS file is missing: "
                + ", ".join(missing)
            )

        topsis_df = topsis_df.sort_values(
            "Rank"
        ).reset_index(drop=True)

        selected_model = str(
            topsis_df.iloc[0]["Model"]
        )

        if selected_model not in MODEL_PATHS:

            raise ValueError(
                f"Unknown selected model: "
                f"{selected_model}"
            )

        print(
            "\nCSV-specific TOPSIS winner:"
        )

        print(
            selected_model
        )

        print(
            f"TOPSIS score: "
            f"{topsis_df.iloc[0]['TOPSIS Score']:.6f}"
        )

        return selected_model

    # --------------------------------------------------------
    # LOAD SELECTED MODEL
    # --------------------------------------------------------

    def load_model(self, selected_model):

        model_path = MODEL_PATHS[
            selected_model
        ]

        if not model_path.exists():

            raise FileNotFoundError(
                f"Model not found: "
                f"{model_path}"
            )

        print(
            f"\nLoading model:\n"
            f"{model_path}"
        )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        print(
            f"Input shape  : "
            f"{model.input_shape}"
        )

        print(
            f"Output shape : "
            f"{model.output_shape}"
        )

        expected_shape = (
            None,
            SEQUENCE_LENGTH,
            FEATURE_COUNT
        )

        if model.input_shape != expected_shape:

            raise ValueError(
                f"Model input mismatch.\n"
                f"Expected: {expected_shape}\n"
                f"Got: {model.input_shape}"
            )

        return model

    # --------------------------------------------------------
    # SHAP
    # --------------------------------------------------------

    def explain(
        self,
        model,
        X_sequences,
        selected_model
    ):

        print(
            "\nPreparing SHAP background..."
        )

        # Keep background deliberately small
        # to avoid memory problems.
        background_count = min(
            100,
            len(X_sequences)
        )

        background = X_sequences[
            :background_count
        ].astype(
            np.float32,
            copy=False
        )

        # Explain the final complete sequence
        explain_input = X_sequences[
            -1:
        ].astype(
            np.float32,
            copy=False
        )

        print(
            f"Background sequences: "
            f"{background.shape}"
        )

        print(
            f"Explained sequence  : "
            f"{explain_input.shape}"
        )

        print(
            "\nCreating GradientExplainer..."
        )

        explainer = shap.GradientExplainer(
            model,
            background
        )

        print(
            "Calculating SHAP values..."
        )

        shap_values = explainer.shap_values(
            explain_input
        )

        # SHAP can return a list for
        # single-output models.
        if isinstance(
            shap_values,
            list
        ):

            shap_values = (
                shap_values[0]
            )

        shap_values = np.asarray(
            shap_values
        )

        print(
            f"Raw SHAP shape: "
            f"{shap_values.shape}"
        )

        # Remove final output dimension
        # if present.
        if shap_values.ndim == 4:

            if shap_values.shape[-1] == 1:

                shap_values = (
                    shap_values[..., 0]
                )

        if shap_values.ndim != 3:

            raise ValueError(
                "Unexpected SHAP shape: "
                f"{shap_values.shape}"
            )

        # Expected:
        # (1, 10, 260)
        if shap_values.shape[1] != (
            SEQUENCE_LENGTH
        ):

            raise ValueError(
                "Unexpected timestep dimension."
            )

        if shap_values.shape[2] != (
            FEATURE_COUNT
        ):

            raise ValueError(
                "Unexpected feature dimension."
            )

        # ----------------------------------------------------
        # Aggregate across 10 timesteps
        # ----------------------------------------------------

        mean_abs_shap = np.mean(
            np.abs(shap_values[0]),
            axis=0
        )

        mean_signed_shap = np.mean(
            shap_values[0],
            axis=0
        )

        feature_names = (
            self.preprocessing_service
            .feature_names
        )

        if len(feature_names) != FEATURE_COUNT:

            raise ValueError(
                "Feature-name count mismatch."
            )

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Mean_Abs_SHAP": mean_abs_shap,
            "Mean_SHAP": mean_signed_shap,
        })

        importance_df = (
            importance_df
            .sort_values(
                "Mean_Abs_SHAP",
                ascending=False
            )
            .reset_index(drop=True)
        )

        importance_df[
            "Rank"
        ] = (
            np.arange(
                len(importance_df)
            ) + 1
        )

        top20_df = (
            importance_df
            .head(20)
            .copy()
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        probability = float(
            model.predict(
                explain_input,
                verbose=0
            )[0][0]
        )

        prediction = int(
            probability >= 0.50
        )

        label = (
            "Attack"
            if prediction == 1
            else "Normal"
        )

        summary_df = pd.DataFrame([
            {
                "CSV": self.csv_path.name,
                "Selected_Model": selected_model,
                "Probability": probability,
                "Prediction": prediction,
                "Prediction_Label": label,
                "Threshold": 0.50,
                "Sequence_Index": len(
                    X_sequences
                ) - 1,
            }
        ])

        # ----------------------------------------------------
        # Save CSV-specific outputs
        # ----------------------------------------------------

        importance_path = (
            OUTPUT_DIR /
            f"{self.stem}_shap_feature_importance.csv"
        )

        top20_path = (
            OUTPUT_DIR /
            f"{self.stem}_shap_top20_features.csv"
        )

        summary_path = (
            OUTPUT_DIR /
            f"{self.stem}_shap_prediction_summary.csv"
        )

        importance_df.to_csv(
            importance_path,
            index=False
        )

        top20_df.to_csv(
            top20_path,
            index=False
        )

        summary_df.to_csv(
            summary_path,
            index=False
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("SHAP RESULT")
        print("=" * 70)

        print(
            f"Selected model : {selected_model}"
        )

        print(
            f"Probability    : {probability:.6f}"
        )

        print(
            f"Prediction     : {label}"
        )

        print("\nTop 20 SHAP features:")

        print(
            top20_df[
                [
                    "Rank",
                    "Feature",
                    "Mean_Abs_SHAP",
                    "Mean_SHAP",
                ]
            ].to_string(
                index=False
            )
        )

        print("\nSaved:")
        print(importance_path)
        print(top20_path)
        print(summary_path)

        print("=" * 70)

        return {
            "selected_model": selected_model,
            "probability": probability,
            "prediction": prediction,
            "importance": importance_df,
            "top20": top20_df,
            "summary": summary_df,
        }

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self):

        df = self.load_csv()

        X_sequences, _ = (
            self.preprocess(df)
        )

        selected_model = (
            self.get_selected_model()
        )

        model = self.load_model(
            selected_model
        )

        return self.explain(
            model,
            X_sequences,
            selected_model
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print(
            "Usage:\n"
            "python -u inference\\shap_service.py "
            "data\\dataset2_100k.csv"
        )

        sys.exit(1)

    csv_path = sys.argv[1]

    service = SHAPService(
        csv_path
    )

    service.run()

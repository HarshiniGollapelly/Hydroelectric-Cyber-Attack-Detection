

from pathlib import Path
import pickle

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


# ============================================================
# DEPLOYMENT ARTIFACTS
# ============================================================

FEATURE_NAMES_PATH = MODELS_DIR / "lstm_feature_names_260.pkl"
SCALER_PATH = MODELS_DIR / "scaler_lstm_260.pkl"
MEDIANS_PATH = MODELS_DIR / "train_medians_lstm_260.pkl"


SEQUENCE_LENGTH = 10
EXPECTED_FEATURE_COUNT = 260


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


# ============================================================
# DATASET 1 TRAINING MODES
# ============================================================

TRAINING_MODES = {
    "common[0].Md": 1,
    "common[0].Opt": 0,
    "common[0].Vr": 0,
    "common[0].SN": 0,
}


# ============================================================
# PREPROCESSING SERVICE
# ============================================================

class PreprocessingService:
    """
    Exact preprocessing pipeline for the four trained LSTM models.

    Locked configuration:

        Features       : 260
        Sequence       : 10 timesteps
        Scaler          : Dataset 1 training scaler
        Imputation      : Dataset 1 training medians
        Categorical     : fixed mappings
        Retraining      : none
        Refitting       : none
    """

    # --------------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------------

    def __init__(self):

        self.feature_names = self._load_pickle(
            FEATURE_NAMES_PATH
        )

        self.scaler = self._load_pickle(
            SCALER_PATH
        )

        self.train_medians = self._load_pickle(
            MEDIANS_PATH
        )

        self._validate_artifacts()

        print("=" * 60)
        print("PREPROCESSING SERVICE")
        print("=" * 60)

        print(
            f"Locked feature count : "
            f"{len(self.feature_names)}"
        )

        print(
            f"Sequence length      : "
            f"{SEQUENCE_LENGTH}"
        )

        print(
            "Scaler source        : "
            "Dataset 1 training data"
        )

        print(
            "Median source        : "
            "Dataset 1 training data"
        )

        print("=" * 60)

    # --------------------------------------------------------
    # LOAD PICKLE
    # --------------------------------------------------------

    @staticmethod
    def _load_pickle(path):

        if not path.exists():

            raise FileNotFoundError(
                "Required deployment artifact not found:\n"
                f"{path}"
            )

        with open(
            path,
            "rb"
        ) as f:

            return pickle.load(f)

    # --------------------------------------------------------
    # VALIDATE ARTIFACTS
    # --------------------------------------------------------

    def _validate_artifacts(self):

        # Feature count
        if len(self.feature_names) != EXPECTED_FEATURE_COUNT:

            raise ValueError(
                f"Expected "
                f"{EXPECTED_FEATURE_COUNT} features, "
                f"but feature artifact contains "
                f"{len(self.feature_names)}."
            )

        # Scaler
        if not hasattr(
            self.scaler,
            "n_features_in_"
        ):

            raise ValueError(
                "Loaded scaler does not contain "
                "n_features_in_."
            )

        if (
            self.scaler.n_features_in_
            != EXPECTED_FEATURE_COUNT
        ):

            raise ValueError(
                f"Expected scaler with "
                f"{EXPECTED_FEATURE_COUNT} features, "
                f"but found "
                f"{self.scaler.n_features_in_}."
            )

        # Medians
        if len(
            self.train_medians
        ) != EXPECTED_FEATURE_COUNT:

            raise ValueError(
                f"Expected "
                f"{EXPECTED_FEATURE_COUNT} training medians, "
                f"but found "
                f"{len(self.train_medians)}."
            )

    # --------------------------------------------------------
    # CATEGORICAL CONVERSION
    # --------------------------------------------------------

    def _map_categorical_columns(
        self,
        df
    ):

        data = df.copy()

        for column, mapping in (
            CATEGORY_MAPPINGS.items()
        ):

            if column not in data.columns:
                continue

            data[column] = data[column].map(
                mapping
            )

            # Dataset 1 training mode
            data[column] = data[column].fillna(
                TRAINING_MODES[column]
            )

        return data

    # --------------------------------------------------------
    # FEATURE PREPARATION
    # --------------------------------------------------------

    def prepare_features(
        self,
        df
    ):

        if not isinstance(
            df,
            pd.DataFrame
        ):

            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        data = df.copy()

        # ----------------------------------------------------
        # Remove Label from model input
        # ----------------------------------------------------

        if "Label" in data.columns:

            data = data.drop(
                columns=["Label"]
            )

        # ----------------------------------------------------
        # Check required features
        # ----------------------------------------------------

        missing_features = [
            feature
            for feature in self.feature_names
            if feature not in data.columns
        ]

        if missing_features:

            raise ValueError(
                "Dataset is missing required LSTM features.\n"
                f"Missing count: "
                f"{len(missing_features)}\n"
                f"First missing features: "
                f"{missing_features[:10]}"
            )

        # ----------------------------------------------------
        # Exact training feature order
        # ----------------------------------------------------

        data = data[
            self.feature_names
        ].copy()

        # ----------------------------------------------------
        # Fixed categorical mappings
        # ----------------------------------------------------

        data = self._map_categorical_columns(
            data
        )

        # ----------------------------------------------------
        # Numeric conversion
        # ----------------------------------------------------

        data = data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # ----------------------------------------------------
        # Infinite → NaN
        # ----------------------------------------------------

        data = data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # ----------------------------------------------------
        # Training-only median imputation
        # ----------------------------------------------------

        missing_before = int(
            data.isnull()
            .sum()
            .sum()
        )

        if missing_before > 0:

            for column in self.feature_names:

                if data[column].isnull().any():

                    median_value = (
                        self.train_medians[column]
                    )

                    data[column] = (
                        data[column]
                        .fillna(median_value)
                    )

        missing_after = int(
            data.isnull()
            .sum()
            .sum()
        )

        if missing_after > 0:

            raise ValueError(
                "Missing values remain after "
                "training-only median imputation: "
                f"{missing_after}"
            )

        # ----------------------------------------------------
        # Final finite validation
        # ----------------------------------------------------

        numeric_values = data.to_numpy()

        if not np.isfinite(
            numeric_values
        ).all():

            raise ValueError(
                "Non-finite values remain after preprocessing."
            )

        return (
            data.astype(np.float32),
            missing_before
        )

    # --------------------------------------------------------
    # SCALE FEATURES
    # --------------------------------------------------------

    def scale_features(
        self,
        data
    ):

        if not isinstance(
            data,
            pd.DataFrame
        ):

            raise TypeError(
                "scale_features expects a pandas DataFrame."
            )

        # ----------------------------------------------------
        # Verify exact feature order
        # ----------------------------------------------------

        if list(
            data.columns
        ) != list(
            self.feature_names
        ):

            raise ValueError(
                "Feature order does not match "
                "the locked 260-feature training order."
            )

        # ----------------------------------------------------
        # Transform only
        # ----------------------------------------------------

        scaled = self.scaler.transform(
            data
        )

        scaled = np.asarray(
            scaled,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # Validate
        # ----------------------------------------------------

        if not np.isfinite(
            scaled
        ).all():

            raise ValueError(
                "Scaled data contains NaN "
                "or infinite values."
            )

        return scaled

    # --------------------------------------------------------
    # CREATE SEQUENCES
    # --------------------------------------------------------

    @staticmethod
    def create_sequences(
        X_scaled,
        sequence_length=SEQUENCE_LENGTH
    ):

        if not isinstance(
            X_scaled,
            np.ndarray
        ):

            X_scaled = np.asarray(
                X_scaled,
                dtype=np.float32
            )

        # ----------------------------------------------------
        # 2D validation
        # ----------------------------------------------------

        if X_scaled.ndim != 2:

            raise ValueError(
                "Expected 2D scaled data, "
                f"received shape "
                f"{X_scaled.shape}"
            )

        # ----------------------------------------------------
        # Feature validation
        # ----------------------------------------------------

        if (
            X_scaled.shape[1]
            != EXPECTED_FEATURE_COUNT
        ):

            raise ValueError(
                f"Expected "
                f"{EXPECTED_FEATURE_COUNT} features, "
                f"received "
                f"{X_scaled.shape[1]}"
            )

        # ----------------------------------------------------
        # Minimum rows
        # ----------------------------------------------------

        if len(X_scaled) < sequence_length:

            raise ValueError(
                f"At least "
                f"{sequence_length} observations "
                "are required to create one sequence."
            )

        # ----------------------------------------------------
        # Sequence creation
        # ----------------------------------------------------

        sequences = []

        for i in range(
            sequence_length - 1,
            len(X_scaled)
        ):

            sequences.append(
                X_scaled[
                    i - sequence_length + 1 :
                    i + 1
                ]
            )

        sequences = np.asarray(
            sequences,
            dtype=np.float32
        )

        return sequences

    # --------------------------------------------------------
    # COMPLETE PREPROCESSING
    # --------------------------------------------------------

    def preprocess(
        self,
        df
    ):

        clean_data, missing_before = (
            self.prepare_features(df)
        )

        scaled_data = (
            self.scale_features(
                clean_data
            )
        )

        sequences = (
            self.create_sequences(
                scaled_data
            )
        )

        # ----------------------------------------------------
        # IMPORTANT:
        # Return dictionary.
        # csv_topsis_service.py must use:
        #
        # result["scaled_data"]
        # result["sequences"]
        #
        # ----------------------------------------------------

        return {
            "clean_data": clean_data,

            "scaled_data": scaled_data,

            "sequences": sequences,

            "missing_before_imputation":
                missing_before,
        }


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("PREPROCESSING ARTIFACT TEST")
    print("=" * 60)

    service = PreprocessingService()

    print(
        "\nArtifacts loaded successfully."
    )

    print(
        "Feature count:",
        len(service.feature_names)
    )

    print(
        "First 5 features:",
        service.feature_names[:5]
    )

    print(
        "Last 5 features:",
        service.feature_names[-5:]
    )

    print(
        "\nPreprocessing service test completed."
    )
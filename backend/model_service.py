from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


MODEL_PATHS = {
    "LSTM Baseline": MODELS_DIR / "01_lstm_best.keras",
    "LSTM + EO": MODELS_DIR / "02_lstm_eo_best.keras",
    "LSTM + GRU": MODELS_DIR / "05_lstm_gru_best.keras",
    "LSTM + GRU + EO": MODELS_DIR / "06_lstm_gru_eo_best.keras",
}


SEQUENCE_LENGTH = 10
FEATURE_COUNT = 260
THRESHOLD = 0.50

# Memory-safe inference batch size
PREDICTION_BATCH_SIZE = 256


class ModelService:

    def __init__(self):

        self.models = {}

        self.load_models()

    def load_models(self):

        print("=" * 60)
        print("LOADING LSTM MODELS")
        print("=" * 60)

        for model_name, model_path in MODEL_PATHS.items():

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}"
                )

            print(f"\nLoading: {model_name}")
            print(f"Path   : {model_path}")

            model = tf.keras.models.load_model(
                model_path,
                compile=False
            )

            self.models[model_name] = model

            print(
                f"Input shape : {model.input_shape}"
            )

            print(
                f"Output shape: {model.output_shape}"
            )

            print(
                f"Parameters  : {model.count_params()}"
            )

        print("\n" + "=" * 60)
        print("ALL FOUR MODELS LOADED SUCCESSFULLY")
        print("=" * 60)

    def predict(self, X):

        X = np.asarray(
            X,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # INPUT VALIDATION
        # ----------------------------------------------------

        if X.ndim != 3:
            raise ValueError(
                f"Expected 3D input "
                f"(samples, 10, 260), "
                f"received shape: {X.shape}"
            )

        if (
            X.shape[1] != SEQUENCE_LENGTH
            or X.shape[2] != FEATURE_COUNT
        ):
            raise ValueError(
                f"Expected input shape "
                f"(*, {SEQUENCE_LENGTH}, {FEATURE_COUNT}), "
                f"received shape: {X.shape}"
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        # ----------------------------------------------------
        # MEMORY-SAFE BATCH INFERENCE
        # ----------------------------------------------------

        results = {}

        total_samples = len(X)

        print(
            f"\nInference samples : {total_samples}"
        )

        print(
            f"Batch size        : "
            f"{PREDICTION_BATCH_SIZE}"
        )

        print(
            f"Number of batches : "
            f"{int(np.ceil(total_samples / PREDICTION_BATCH_SIZE))}"
        )

        for model_name, model in self.models.items():

            print(
                f"\nRunning: {model_name}"
            )

            probability_batches = []

            for start in range(
                0,
                total_samples,
                PREDICTION_BATCH_SIZE
            ):

                end = min(
                    start + PREDICTION_BATCH_SIZE,
                    total_samples
                )

                X_batch = X[start:end]

                batch_probabilities = model.predict(
                    X_batch,
                    batch_size=PREDICTION_BATCH_SIZE,
                    verbose=0
                ).reshape(-1)

                probability_batches.append(
                    batch_probabilities
                )

            probabilities = np.concatenate(
                probability_batches
            ).astype(
                np.float32
            )

            predictions = (
                probabilities >= THRESHOLD
            ).astype(
                np.int32
            )

            # ------------------------------------------------
            # VALIDATE OUTPUT
            # ------------------------------------------------

            if len(probabilities) != total_samples:
                raise ValueError(
                    f"{model_name}: probability count "
                    f"does not match input sample count."
                )

            if len(predictions) != total_samples:
                raise ValueError(
                    f"{model_name}: prediction count "
                    f"does not match input sample count."
                )

            if not np.isfinite(
                probabilities
            ).all():
                raise ValueError(
                    f"{model_name}: predictions contain "
                    f"NaN or infinite values."
                )

            results[model_name] = {
                "probabilities": probabilities,
                "predictions": predictions,
            }

            normal_count = int(
                np.sum(predictions == 0)
            )

            attack_count = int(
                np.sum(predictions == 1)
            )

            print(
                f"  Normal predictions: {normal_count}"
            )

            print(
                f"  Attack predictions: {attack_count}"
            )

            print(
                f"  Probability range : "
                f"{probabilities.min():.6f} - "
                f"{probabilities.max():.6f}"
            )

        return results


if __name__ == "__main__":

    service = ModelService()

    print(
        "\nModel service test completed."
    )

    print(
        "Models loaded:",
        list(service.models.keys())
    )
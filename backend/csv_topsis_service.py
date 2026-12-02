# ==============================================================
# CSV-SPECIFIC TOPSIS SERVICE
# ==============================================================
#
# Purpose:
#   1. Load one CSV dataset safely using chunked reading
#   2. Keep only the locked 260 LSTM features + Label
#   3. Use the existing deployment preprocessing
#   4. Create 10-timestep sequences
#   5. Run ALL FOUR saved LSTM models
#   6. Calculate 7 evaluation metrics independently for this CSV
#   7. Calculate TOPSIS independently for this CSV
#   8. Select the Rank-1 model
#   9. Save CSV-specific metrics, TOPSIS and predictions
#
# IMPORTANT:
#   - No retraining
#   - No DDPG
#   - No Dataset-2 hardcoded metrics
#   - No reuse of another CSV's TOPSIS result
#   - Uses the same locked 260-feature preprocessing for every CSV
#   - TOPSIS is recalculated separately for every CSV
# ==============================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
)

# --------------------------------------------------------------
# Make project root importable
# --------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------
# Import existing project services
# --------------------------------------------------------------

from backend.preprocessing import PreprocessingService
from backend.model_service import ModelService


# ==============================================================
# CSV TOPSIS SERVICE
# ==============================================================

class CSVTopsisService:

    # ----------------------------------------------------------
    # TOPSIS / evaluation configuration
    # ----------------------------------------------------------

    MODEL_NAMES = [
        "LSTM Baseline",
        "LSTM + EO",
        "LSTM + GRU",
        "LSTM + GRU + EO",
    ]

    METRIC_NAMES = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
        "MCC",
        "ROC-AUC",
    ]

    TOPSIS_WEIGHTS = np.array(
        [
            1 / 7,
            1 / 7,
            1 / 7,
            1 / 7,
            1 / 7,
            1 / 7,
            1 / 7,
        ],
        dtype=np.float64,
    )

    CHUNK_SIZE = 5000
    SEQUENCE_LENGTH = 10

    # ----------------------------------------------------------
    # Constructor
    # ----------------------------------------------------------

    def __init__(self):

        print("=" * 70)
        print("CSV-SPECIFIC TOPSIS SERVICE")
        print("=" * 70)

        # Existing locked preprocessing service
        self.preprocessing_service = PreprocessingService()

        # Existing four-model service
        self.model_service = ModelService()

        # Obtain the locked feature names from preprocessing
        self.locked_features = list(
            self.preprocessing_service.feature_names
        )

        if len(self.locked_features) != 260:
            raise ValueError(
                "Deployment feature configuration is incorrect.\n"
                f"Expected: 260 features\n"
                f"Found   : {len(self.locked_features)}"
            )

        print()
        print("CSV TOPSIS CONFIGURATION")
        print("-" * 60)
        print(f"Locked LSTM features : {len(self.locked_features)}")
        print(f"Sequence length      : {self.SEQUENCE_LENGTH}")
        print(f"CSV chunk size       : {self.CHUNK_SIZE}")
        print("TOPSIS metrics       : 7")
        print("TOPSIS weights       : Equal (1/7 each)")
        print("-" * 60)

    # ==========================================================
    # LOAD CSV - MEMORY SAFE
    # ==========================================================

    def load_csv(self, csv_path):

        """
        Memory-safe CSV loader.

        The original Dataset 2 contains 725 columns.
        The LSTM deployment pipeline requires only:

            260 locked features + Label

        Therefore this function:

            1. Reads the CSV header only.
            2. Validates all 260 features.
            3. Reads only required columns.
            4. Reads them in 5,000-row chunks.
            5. Combines the chunks.

        This avoids loading all 725 columns into memory at once.
        """

        csv_path = Path(csv_path).resolve()

        if not csv_path.exists():
            raise FileNotFoundError(
                f"CSV file not found:\n{csv_path}"
            )

        print()
        print("=" * 60)
        print("LOADING CSV")
        print("=" * 60)
        print(csv_path)

        # ------------------------------------------------------
        # Required columns
        # ------------------------------------------------------

        required_columns = (
            self.locked_features + ["Label"]
        )

        # ------------------------------------------------------
        # Read header only
        # ------------------------------------------------------

        print()
        print("Reading CSV header...")

        header = pd.read_csv(
            csv_path,
            nrows=0
        )

        csv_columns = header.columns.tolist()

        print(f"CSV columns             : {len(csv_columns)}")

        # ------------------------------------------------------
        # Check Label
        # ------------------------------------------------------

        if "Label" not in csv_columns:
            raise ValueError(
                "CSV does not contain the required 'Label' column."
            )

        # ------------------------------------------------------
        # Check missing locked features
        # ------------------------------------------------------

        missing_features = [
            feature
            for feature in self.locked_features
            if feature not in csv_columns
        ]

        if missing_features:

            print()
            print("ERROR: REQUIRED FEATURES ARE MISSING")
            print(f"Missing count: {len(missing_features)}")

            for feature in missing_features[:20]:
                print(f"  - {feature}")

            if len(missing_features) > 20:
                print(
                    f"  ... and "
                    f"{len(missing_features) - 20} more"
                )

            raise ValueError(
                f"Dataset is missing "
                f"{len(missing_features)} required "
                f"LSTM features."
            )

        # ------------------------------------------------------
        # Identify extra columns
        # ------------------------------------------------------

        extra_columns = [
            column
            for column in csv_columns
            if column not in required_columns
        ]

        print()
        print("COLUMN VALIDATION")
        print("-" * 60)
        print(
            f"Required LSTM features : "
            f"{len(self.locked_features)}"
        )
        print(
            f"Label column            : Label"
        )
        print(
            f"Extra CSV columns       : "
            f"{len(extra_columns)}"
        )
        print(
            "Extra columns will NOT be loaded."
        )
        print("-" * 60)

        # ------------------------------------------------------
        # Chunked loading
        # ------------------------------------------------------

        print()
        print("CHUNKED CSV LOADING")
        print("-" * 60)

        chunks = []
        total_rows = 0
        chunk_number = 0

        try:

            for chunk in pd.read_csv(
                csv_path,
                usecols=required_columns,
                chunksize=self.CHUNK_SIZE,
                low_memory=True
            ):

                chunk_number += 1

                chunks.append(chunk)

                total_rows += len(chunk)

                print(
                    f"Chunk {chunk_number:02d} | "
                    f"Rows loaded: {total_rows:,}"
                )

        except pd.errors.ParserError as error:

            print()
            print("CSV PARSER ERROR")
            print(error)

            raise

        except MemoryError:

            print()
            print(
                "MEMORY ERROR while reading the CSV."
            )

            raise

        # ------------------------------------------------------
        # Ensure at least one chunk
        # ------------------------------------------------------

        if not chunks:
            raise ValueError(
                "CSV contains no data rows."
            )

        # ------------------------------------------------------
        # Combine chunks
        # ------------------------------------------------------

        print()
        print("Combining retained columns...")

        df = pd.concat(
            chunks,
            axis=0,
            ignore_index=True
        )

        # Release chunk references
        del chunks

        # ------------------------------------------------------
        # Exact column order
        # ------------------------------------------------------

        df = df[required_columns]

        # ------------------------------------------------------
        # Report
        # ------------------------------------------------------

        print()
        print("=" * 60)
        print("CSV LOADED SUCCESSFULLY")
        print("=" * 60)

        print(
            f"Final loaded shape       : {df.shape}"
        )

        print(
            f"Rows                     : "
            f"{len(df):,}"
        )

        print(
            f"LSTM features            : "
            f"{len(self.locked_features)}"
        )

        print(
            f"Columns loaded           : "
            f"{len(df.columns)}"
        )

        print(
            f"Extra columns ignored    : "
            f"{len(extra_columns)}"
        )

        # ------------------------------------------------------
        # Validate labels
        # ------------------------------------------------------

        if df["Label"].isna().any():

            raise ValueError(
                "Label column contains missing values."
            )

        labels_numeric = pd.to_numeric(
            df["Label"],
            errors="coerce"
        )

        if labels_numeric.isna().any():

            raise ValueError(
                "Label column contains non-numeric values."
            )

        labels_numeric = labels_numeric.astype(
            np.int32
        )

        unique_labels = sorted(
            labels_numeric.unique().tolist()
        )

        print()
        print(
            f"Label values             : "
            f"{unique_labels}"
        )

        if not set(unique_labels).issubset({0, 1}):

            raise ValueError(
                "Label column must contain only "
                "binary values 0 and 1."
            )

        print(
            f"Label 0 count            : "
            f"{int((labels_numeric == 0).sum()):,}"
        )

        print(
            f"Label 1 count            : "
            f"{int((labels_numeric == 1).sum()):,}"
        )

        return df, csv_path

    # ==========================================================
    # METRIC CALCULATION
    # ==========================================================

    @staticmethod
    def calculate_metrics(
        y_true,
        y_pred,
        y_prob
    ):

        """
        Calculate the required seven evaluation metrics
        for ONE model on ONE CSV dataset.
        """

        y_true = np.asarray(
            y_true,
            dtype=np.int32
        )

        y_pred = np.asarray(
            y_pred,
            dtype=np.int32
        )

        y_prob = np.asarray(
            y_prob,
            dtype=np.float64
        )

        # ------------------------------------------------------
        # Confusion matrix
        # ------------------------------------------------------

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        # ------------------------------------------------------
        # Seven metrics
        # ------------------------------------------------------

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        # Specificity
        if (tn + fp) > 0:

            specificity = tn / (
                tn + fp
            )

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

        # ROC-AUC
        try:

            if len(np.unique(y_true)) == 2:

                roc_auc = roc_auc_score(
                    y_true,
                    y_prob
                )

            else:

                roc_auc = np.nan

        except Exception:

            roc_auc = np.nan

        return {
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

    # ==========================================================
    # TOPSIS CALCULATION
    # ==========================================================

    def calculate_topsis(
        self,
        metrics_df
    ):

        """
        Perform TOPSIS independently for the current CSV.

        All seven metrics are benefit criteria:

            Accuracy
            Precision
            Recall
            F1
            Specificity
            MCC
            ROC-AUC

        Higher is better for every criterion.
        """

        print()
        print("=" * 60)
        print("CALCULATING CSV-SPECIFIC TOPSIS")
        print("=" * 60)

        decision_matrix = metrics_df[
            self.METRIC_NAMES
        ].astype(
            np.float64
        ).to_numpy()

        # ------------------------------------------------------
        # Handle NaN / Inf safely
        # ------------------------------------------------------

        decision_matrix = np.nan_to_num(
            decision_matrix,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        # ------------------------------------------------------
        # Step 1: Vector normalization
        # ------------------------------------------------------

        denominator = np.sqrt(
            np.sum(
                decision_matrix ** 2,
                axis=0
            )
        )

        # Avoid division by zero
        denominator[
            denominator == 0
        ] = 1.0

        normalized_matrix = (
            decision_matrix /
            denominator
        )

        # ------------------------------------------------------
        # Step 2: Apply weights
        # ------------------------------------------------------

        weighted_matrix = (
            normalized_matrix *
            self.TOPSIS_WEIGHTS
        )

        # ------------------------------------------------------
        # Step 3: Ideal best / worst
        #
        # All criteria are BENEFIT criteria.
        # Therefore:
        #
        # Ideal best  = column maximum
        # Ideal worst = column minimum
        # ------------------------------------------------------

        ideal_best = np.max(
            weighted_matrix,
            axis=0
        )

        ideal_worst = np.min(
            weighted_matrix,
            axis=0
        )

        # ------------------------------------------------------
        # Step 4: Distance from ideal best
        # ------------------------------------------------------

        distance_best = np.sqrt(
            np.sum(
                (
                    weighted_matrix -
                    ideal_best
                ) ** 2,
                axis=1
            )
        )

        # ------------------------------------------------------
        # Step 5: Distance from ideal worst
        # ------------------------------------------------------

        distance_worst = np.sqrt(
            np.sum(
                (
                    weighted_matrix -
                    ideal_worst
                ) ** 2,
                axis=1
            )
        )

        # ------------------------------------------------------
        # Step 6: TOPSIS closeness coefficient
        # ------------------------------------------------------

        denominator_score = (
            distance_best +
            distance_worst
        )

        topsis_score = np.divide(
            distance_worst,
            denominator_score,
            out=np.zeros_like(
                distance_worst
            ),
            where=(
                denominator_score != 0
            )
        )

        # ------------------------------------------------------
        # Build result
        # ------------------------------------------------------

        result_df = metrics_df.copy()

        result_df[
            "TOPSIS Score"
        ] = topsis_score

        result_df[
            "Rank"
        ] = (
            result_df[
                "TOPSIS Score"
            ]
            .rank(
                ascending=False,
                method="min"
            )
            .astype(int)
        )

        result_df = result_df.sort_values(
            by=[
                "Rank",
                "TOPSIS Score"
            ],
            ascending=[
                True,
                False
            ]
        ).reset_index(
            drop=True
        )

        # ------------------------------------------------------
        # Print TOPSIS results
        # ------------------------------------------------------

        print()
        print(
            "TOPSIS RESULTS"
        )
        print("-" * 60)

        for _, row in result_df.iterrows():

            print(
                f"Rank {int(row['Rank'])}: "
                f"{row['Model']}"
            )

            print(
                f"    TOPSIS Score : "
                f"{row['TOPSIS Score']:.6f}"
            )

        print("-" * 60)

        selected_row = result_df.iloc[0]

        print()
        print(
            "SELECTED MODEL"
        )

        print(
            f"Model : "
            f"{selected_row['Model']}"
        )

        print(
            f"Score : "
            f"{selected_row['TOPSIS Score']:.6f}"
        )

        return result_df

    # ==========================================================
    # SAVE RESULTS
    # ==========================================================

    def save_results(
        self,
        csv_path,
        metrics_df,
        topsis_df,
        predictions_df
    ):

        """
        Save all results separately for this CSV.

        Example for:
            dataset2_100k.csv

        Output:
            dataset2_100k_metrics.csv
            dataset2_100k_topsis.csv
            dataset2_100k_predictions.csv
        """

        output_dir = (
            PROJECT_ROOT /
            "output"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        stem = csv_path.stem

        metrics_path = (
            output_dir /
            f"{stem}_metrics.csv"
        )

        topsis_path = (
            output_dir /
            f"{stem}_topsis.csv"
        )

        predictions_path = (
            output_dir /
            f"{stem}_predictions.csv"
        )

        # ------------------------------------------------------
        # Save
        # ------------------------------------------------------

        metrics_df.to_csv(
            metrics_path,
            index=False
        )

        topsis_df.to_csv(
            topsis_path,
            index=False
        )

        predictions_df.to_csv(
            predictions_path,
            index=False
        )

        # ------------------------------------------------------
        # Report
        # ------------------------------------------------------

        print()
        print("=" * 60)
        print("RESULT FILES SAVED")
        print("=" * 60)

        print(
            f"Metrics      : {metrics_path}"
        )

        print(
            f"TOPSIS       : {topsis_path}"
        )

        print(
            f"Predictions  : {predictions_path}"
        )

        return (
            metrics_path,
            topsis_path,
            predictions_path
        )

    # ==========================================================
    # MAIN RUN
    # ==========================================================

    def run(
        self,
        csv_path
    ):

        """
        Complete per-CSV evaluation pipeline.
        """

        # ------------------------------------------------------
        # 1. Load CSV
        # ------------------------------------------------------

        df, csv_path = self.load_csv(
            csv_path
        )

        # ------------------------------------------------------
        # 2. Preserve labels BEFORE preprocessing
        # ------------------------------------------------------

        y_raw = pd.to_numeric(
            df["Label"],
            errors="coerce"
        ).astype(
            np.int32
        ).to_numpy()

        # ------------------------------------------------------
        # 3. Preprocess using EXISTING deployment service
        #
        # IMPORTANT:
        #   - Uses locked 260 features
        #   - Uses Dataset 1 training medians
        #   - Uses Dataset 1 training scaler
        #   - No refitting
        # ------------------------------------------------------

        print()
        print("=" * 60)
        print("PREPROCESSING CURRENT CSV")
        print("=" * 60)

        preprocessed = (
            self.preprocessing_service.preprocess(
                df
            )
        )

        X_sequences = preprocessed[
            "sequences"
        ]

        # ------------------------------------------------------
        # 4. Validate sequence shape
        # ------------------------------------------------------

        print()
        print(
            f"Sequence shape            : "
            f"{X_sequences.shape}"
        )

        if X_sequences.ndim != 3:

            raise ValueError(
                "Invalid sequence tensor.\n"
                f"Expected 3D tensor, got "
                f"{X_sequences.ndim}D."
            )

        if X_sequences.shape[1] != (
            self.SEQUENCE_LENGTH
        ):

            raise ValueError(
                "Incorrect sequence length.\n"
                f"Expected: "
                f"{self.SEQUENCE_LENGTH}\n"
                f"Found: "
                f"{X_sequences.shape[1]}"
            )

        if X_sequences.shape[2] != 260:

            raise ValueError(
                "Feature mismatch after preprocessing.\n"
                f"Expected: 260\n"
                f"Found: "
                f"{X_sequences.shape[2]}"
            )

        # ------------------------------------------------------
        # 5. Create sequence-aligned labels
        #
        # Sequence creation uses:
        #
        # rows 0..9    -> label row 9
        # rows 1..10   -> label row 10
        # ...
        #
        # Therefore first 9 raw rows do not have a complete
        # sequence label.
        # ------------------------------------------------------

        if len(y_raw) < self.SEQUENCE_LENGTH:

            raise ValueError(
                "CSV does not contain enough rows "
                "to create a complete sequence."
            )

        y_true = y_raw[
            self.SEQUENCE_LENGTH - 1:
        ]

        # ------------------------------------------------------
        # Validate sequence/label lengths
        # ------------------------------------------------------

        if len(X_sequences) != len(y_true):

            raise ValueError(
                "Sequence/label length mismatch.\n"
                f"Sequences : {len(X_sequences)}\n"
                f"Labels    : {len(y_true)}"
            )

        print(
            f"Sequence-aligned labels   : "
            f"{len(y_true):,}"
        )

        print(
            f"Label 0 after sequencing  : "
            f"{int((y_true == 0).sum()):,}"
        )

        print(
            f"Label 1 after sequencing  : "
            f"{int((y_true == 1).sum()):,}"
        )

        # ------------------------------------------------------
        # 6. Validate sequence values
        # ------------------------------------------------------

        X_sequences = np.asarray(
            X_sequences,
            dtype=np.float32
        )

        if not np.isfinite(
            X_sequences
        ).all():

            raise ValueError(
                "Preprocessed sequences contain "
                "NaN or infinite values."
            )

        # ------------------------------------------------------
        # 7. Run ALL FOUR models ONCE
        # ------------------------------------------------------

        print()
        print("=" * 60)
        print("RUNNING ALL FOUR LSTM MODELS")
        print("=" * 60)

        predictions = (
            self.model_service.predict(
                X_sequences
            )
        )

        # ------------------------------------------------------
        # 8. Verify all four models returned
        # ------------------------------------------------------

        missing_models = [
            model_name
            for model_name in self.MODEL_NAMES
            if model_name not in predictions
        ]

        if missing_models:

            raise RuntimeError(
                "ModelService did not return "
                "all four required models.\n"
                f"Missing: {missing_models}"
            )

        # ------------------------------------------------------
        # 9. Calculate metrics for every model
        # ------------------------------------------------------

        print()
        print("=" * 60)
        print("CALCULATING SEVEN METRICS")
        print("=" * 60)

        metric_rows = []

        prediction_rows = []

        for model_name in self.MODEL_NAMES:

            print()
            print(
                f"Evaluating: {model_name}"
            )

            model_result = predictions[
                model_name
            ]

            probabilities = np.asarray(
                model_result["probabilities"],
                dtype=np.float64
            )

            model_predictions = np.asarray(
                model_result["predictions"],
                dtype=np.int32
            )

            # --------------------------------------------------
            # Validate lengths
            # --------------------------------------------------

            if len(probabilities) != len(y_true):

                raise ValueError(
                    f"{model_name}: probability length "
                    f"does not match labels."
                )

            if len(model_predictions) != len(y_true):

                raise ValueError(
                    f"{model_name}: prediction length "
                    f"does not match labels."
                )

            # --------------------------------------------------
            # Validate probability values
            # --------------------------------------------------

            if not np.isfinite(
                probabilities
            ).all():

                raise ValueError(
                    f"{model_name}: probabilities "
                    f"contain NaN or Inf."
                )

            # --------------------------------------------------
            # Metrics
            # --------------------------------------------------

            metrics = self.calculate_metrics(
                y_true,
                model_predictions,
                probabilities
            )

            row = {
                "Model": model_name,
                **metrics,
            }

            metric_rows.append(
                row
            )

            # --------------------------------------------------
            # Print metrics
            # --------------------------------------------------

            print(
                f"Accuracy    : "
                f"{metrics['Accuracy']:.6f}"
            )

            print(
                f"Precision   : "
                f"{metrics['Precision']:.6f}"
            )

            print(
                f"Recall      : "
                f"{metrics['Recall']:.6f}"
            )

            print(
                f"F1          : "
                f"{metrics['F1']:.6f}"
            )

            print(
                f"Specificity : "
                f"{metrics['Specificity']:.6f}"
            )

            print(
                f"MCC         : "
                f"{metrics['MCC']:.6f}"
            )

            print(
                f"ROC-AUC     : "
                f"{metrics['ROC-AUC']:.6f}"
            )

            print(
                "Confusion Matrix:"
            )

            print(
                f"    TN={metrics['TN']} "
                f"FP={metrics['FP']} "
                f"FN={metrics['FN']} "
                f"TP={metrics['TP']}"
            )

            # --------------------------------------------------
            # Save row-level predictions
            # --------------------------------------------------

            for index in range(
                len(probabilities)
            ):

                prediction_rows.append(
                    {
                        "Sequence_Index": index,
                        "Model": model_name,
                        "Probability": float(
                            probabilities[index]
                        ),
                        "Prediction": int(
                            model_predictions[index]
                        ),
                        "Prediction_Label": (
                            "Attack"
                            if model_predictions[index] == 1
                            else "Normal"
                        ),
                        "Actual_Label": int(
                            y_true[index]
                        ),
                    }
                )

        # ------------------------------------------------------
        # 10. Metrics DataFrame
        # ------------------------------------------------------

        metrics_df = pd.DataFrame(
            metric_rows
        )

        # ------------------------------------------------------
        # Ensure exact metric order
        # ------------------------------------------------------

        metrics_df = metrics_df[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "Specificity",
                "MCC",
                "ROC-AUC",
                "TN",
                "FP",
                "FN",
                "TP",
            ]
        ]

        # ------------------------------------------------------
        # 11. CSV-specific TOPSIS
        # ------------------------------------------------------

        topsis_df = self.calculate_topsis(
            metrics_df
        )

        # ------------------------------------------------------
        # 12. Prediction DataFrame
        # ------------------------------------------------------

        predictions_df = pd.DataFrame(
            prediction_rows
        )

        # ------------------------------------------------------
        # 13. Save results
        # ------------------------------------------------------

        self.save_results(
            csv_path,
            metrics_df,
            topsis_df,
            predictions_df
        )

        # ------------------------------------------------------
        # 14. Final selected model
        # ------------------------------------------------------

        selected_row = topsis_df.iloc[0]

        selected_model = (
            selected_row["Model"]
        )

        selected_score = float(
            selected_row["TOPSIS Score"]
        )

        # ------------------------------------------------------
        # Final report
        # ------------------------------------------------------

        print()
        print("=" * 70)
        print("CSV-SPECIFIC TOPSIS COMPLETED")
        print("=" * 70)

        print(
            f"CSV                  : "
            f"{csv_path.name}"
        )

        print(
            f"Rows                 : "
            f"{len(df):,}"
        )

        print(
            f"Sequence samples     : "
            f"{len(X_sequences):,}"
        )

        print(
            f"Features             : 260"
        )

        print(
            f"Models evaluated     : 4"
        )

        print(
            f"Metrics per model    : 7"
        )

        print(
            f"Selected model       : "
            f"{selected_model}"
        )

        print(
            f"TOPSIS score         : "
            f"{selected_score:.6f}"
        )

        print("=" * 70)

        return {
            "csv_path": str(csv_path),
            "metrics": metrics_df,
            "topsis": topsis_df,
            "predictions": predictions_df,
            "selected_model": selected_model,
            "topsis_score": selected_score,
        }


# ==============================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================

def main():

    if len(sys.argv) != 2:

        print()
        print(
            "Usage:"
        )

        print(
            "python -u -m "
            "backend.csv_topsis_service "
            "<csv_path>"
        )

        print()
        print(
            "Example:"
        )

        print(
            "python -u -m "
            "backend.csv_topsis_service "
            "data\\dataset2_100k.csv"
        )

        sys.exit(1)

    csv_path = sys.argv[1]

    try:

        service = CSVTopsisService()

        service.run(
            csv_path
        )

    except KeyboardInterrupt:

        print()
        print(
            "Execution interrupted by user."
        )

        sys.exit(130)

    except Exception as error:

        print()
        print("=" * 70)
        print("CSV TOPSIS SERVICE FAILED")
        print("=" * 70)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 70)

        raise


# ==============================================================
# RUN
# ==============================================================

if __name__ == "__main__":
    main()
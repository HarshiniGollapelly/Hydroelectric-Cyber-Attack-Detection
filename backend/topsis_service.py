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
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"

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

WEIGHTS = np.ones(7) / 7.0


class TOPSISService:

    def __init__(self):
        self.selected_model = None
        self.selected_score = None
        self.last_metrics = None
        self.last_ranking = None

    # =========================================================
    # CALCULATE SEVEN METRICS FROM ACTUAL LABELS + PREDICTIONS
    # =========================================================

    @staticmethod
    def calculate_metrics(y_true, y_pred, y_prob):

        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        y_prob = np.asarray(y_prob).astype(float)

        if len(y_true) != len(y_pred):
            raise ValueError(
                "y_true and y_pred must have the same length."
            )

        if len(y_true) != len(y_prob):
            raise ValueError(
                "y_true and y_prob must have the same length."
            )

        # Confusion matrix components
        tn = np.sum(
            (y_true == 0) & (y_pred == 0)
        )

        fp = np.sum(
            (y_true == 0) & (y_pred == 1)
        )

        fn = np.sum(
            (y_true == 1) & (y_pred == 0)
        )

        tp = np.sum(
            (y_true == 1) & (y_pred == 1)
        )

        # Seven required metrics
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

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        mcc = matthews_corrcoef(
            y_true,
            y_pred
        )

        # ROC-AUC requires both classes
        if len(np.unique(y_true)) == 2:
            roc_auc = roc_auc_score(
                y_true,
                y_prob
            )
        else:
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

    # =========================================================
    # CALCULATE METRICS FOR ALL FOUR MODELS
    # =========================================================

    def evaluate_all_models(
        self,
        y_true,
        predictions
    ):

        """
        predictions format:

        {
            "LSTM Baseline": {
                "probabilities": [...],
                "predictions": [...]
            },

            "LSTM + EO": {
                "probabilities": [...],
                "predictions": [...]
            },

            ...
        }
        """

        rows = []

        for model_name in MODEL_NAMES:

            if model_name not in predictions:
                raise ValueError(
                    f"Missing predictions for: "
                    f"{model_name}"
                )

            model_data = predictions[
                model_name
            ]

            metrics = self.calculate_metrics(
                y_true=y_true,
                y_pred=model_data["predictions"],
                y_prob=model_data["probabilities"],
            )

            row = {
                "Model": model_name,
                **metrics,
            }

            rows.append(row)

        metrics_df = pd.DataFrame(rows)

        self.last_metrics = metrics_df

        return metrics_df

    # =========================================================
    # TOPSIS
    # =========================================================

    def calculate_topsis(
        self,
        metrics_df
    ):

        required = [
            "Model"
        ] + METRIC_NAMES

        missing = [
            column
            for column in required
            if column not in metrics_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing TOPSIS columns: {missing}"
            )

        # TOPSIS requires valid values
        if metrics_df[
            METRIC_NAMES
        ].isnull().any().any():

            raise ValueError(
                "TOPSIS cannot be calculated because "
                "one or more metrics are NaN."
            )

        matrix = metrics_df[
            METRIC_NAMES
        ].to_numpy(
            dtype=float
        )

        # -----------------------------------------------------
        # STEP 1: VECTOR NORMALIZATION
        # -----------------------------------------------------

        denominator = np.sqrt(
            np.sum(
                matrix ** 2,
                axis=0
            )
        )

        normalized = np.zeros_like(
            matrix,
            dtype=float
        )

        for j in range(
            matrix.shape[1]
        ):

            if denominator[j] == 0:
                normalized[:, j] = 0.0

            else:
                normalized[:, j] = (
                    matrix[:, j]
                    / denominator[j]
                )

        # -----------------------------------------------------
        # STEP 2: APPLY EQUAL WEIGHTS
        # -----------------------------------------------------

        weighted = (
            normalized
            * WEIGHTS
        )

        # -----------------------------------------------------
        # STEP 3: IDEAL BEST / IDEAL WORST
        # -----------------------------------------------------

        ideal_best = np.max(
            weighted,
            axis=0
        )

        ideal_worst = np.min(
            weighted,
            axis=0
        )

        # -----------------------------------------------------
        # STEP 4: DISTANCES
        # -----------------------------------------------------

        distance_best = np.sqrt(
            np.sum(
                (
                    weighted
                    - ideal_best
                ) ** 2,
                axis=1
            )
        )

        distance_worst = np.sqrt(
            np.sum(
                (
                    weighted
                    - ideal_worst
                ) ** 2,
                axis=1
            )
        )

        # -----------------------------------------------------
        # STEP 5: TOPSIS SCORE
        # -----------------------------------------------------

        denominator_score = (
            distance_best
            + distance_worst
        )

        scores = np.divide(
            distance_worst,
            denominator_score,
            out=np.zeros_like(
                distance_worst
            ),
            where=denominator_score != 0
        )

        ranking = pd.DataFrame({
            "Model": metrics_df["Model"],
            "TOPSIS_Score": scores,
        })

        ranking = ranking.sort_values(
            "TOPSIS_Score",
            ascending=False
        ).reset_index(
            drop=True
        )

        ranking["Rank"] = (
            np.arange(
                len(ranking)
            ) + 1
        )

        ranking = ranking[
            [
                "Rank",
                "Model",
                "TOPSIS_Score"
            ]
        ]

        # Current best model
        self.selected_model = (
            ranking.iloc[0]["Model"]
        )

        self.selected_score = float(
            ranking.iloc[0]["TOPSIS_Score"]
        )

        self.last_ranking = ranking

        return ranking

    # =========================================================
    # COMPLETE TOPSIS EVALUATION
    # =========================================================

    def evaluate_and_select(
        self,
        y_true,
        predictions
    ):

        metrics_df = (
            self.evaluate_all_models(
                y_true,
                predictions
            )
        )

        # Do not calculate TOPSIS if the
        # ground-truth window has only one class.
        if len(
            np.unique(y_true)
        ) < 2:

            raise ValueError(
                "TOPSIS refresh skipped: "
                "the evaluation window contains "
                "only one class."
            )

        ranking = self.calculate_topsis(
            metrics_df
        )

        return (
            metrics_df,
            ranking
        )

    # =========================================================
    # CURRENT MODEL
    # =========================================================

    def get_selected_model(self):

        if self.selected_model is None:

            raise RuntimeError(
                "No TOPSIS-selected model is available."
            )

        return {
            "model": self.selected_model,
            "score": self.selected_score,
        }

    # =========================================================
    # SAVE RESULTS
    # =========================================================

    def save_results(
        self,
        metrics_df,
        ranking,
        prefix="backend_topsis"
    ):

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        metrics_path = (
            OUTPUT_DIR
            / f"{prefix}_metrics.csv"
        )

        ranking_path = (
            OUTPUT_DIR
            / f"{prefix}_ranking.csv"
        )

        metrics_df.to_csv(
            metrics_path,
            index=False
        )

        ranking.to_csv(
            ranking_path,
            index=False
        )

        return (
            metrics_path,
            ranking_path
        )
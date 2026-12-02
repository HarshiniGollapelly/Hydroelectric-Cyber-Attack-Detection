from pathlib import Path

import numpy as np
import pandas as pd

from backend.topsis_service import (
    TOPSISService,
    MODEL_NAMES,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"

REFRESH_INTERVAL = 500
ROLLING_WINDOW_SIZE = 500


class RollingTOPSISService:
    """
    Maintains TOPSIS model selection using rolling labeled windows.

    Every 500 observations:
        - take the latest 500 complete sequences
        - evaluate all four models
        - calculate seven metrics
        - calculate TOPSIS
        - update the current selected model

    If the window contains only one class, TOPSIS is skipped.
    """

    def __init__(
        self,
        refresh_interval=REFRESH_INTERVAL,
        window_size=ROLLING_WINDOW_SIZE,
    ):

        self.refresh_interval = refresh_interval
        self.window_size = window_size

        self.topsis_service = TOPSISService()

        self.current_model = None
        self.current_score = None

        self.refresh_count = 0
        self.valid_refresh_count = 0
        self.skipped_refresh_count = 0

        self.history = []

    # =========================================================
    # CHECK WHETHER TOPSIS SHOULD REFRESH
    # =========================================================

    def should_refresh(
        self,
        observation_count,
    ):

        if observation_count < self.refresh_interval:
            return False

        return (
            observation_count
            % self.refresh_interval
            == 0
        )

    # =========================================================
    # PROCESS ONE ROLLING WINDOW
    # =========================================================

    def process_window(
        self,
        observation_count,
        y_true,
        predictions,
    ):

        self.refresh_count += 1

        y_true = np.asarray(
            y_true
        ).astype(int)

        # -----------------------------------------------------
        # Validate window size
        # -----------------------------------------------------

        if len(y_true) != self.window_size:

            raise ValueError(
                f"Expected {self.window_size} labels, "
                f"received {len(y_true)}."
            )

        # -----------------------------------------------------
        # Check both classes
        # -----------------------------------------------------

        unique_classes = np.unique(
            y_true
        )

        if len(unique_classes) < 2:

            self.skipped_refresh_count += 1

            result = {
                "observation_count":
                    observation_count,

                "status":
                    "SKIPPED_ONE_CLASS",

                "selected_model":
                    self.current_model,

                "topsis_score":
                    self.current_score,
            }

            self.history.append(result)

            return result

        # -----------------------------------------------------
        # Calculate metrics + TOPSIS
        # -----------------------------------------------------

        try:

            metrics_df, ranking = (
                self.topsis_service
                .evaluate_and_select(
                    y_true=y_true,
                    predictions=predictions,
                )
            )

        except ValueError as exc:

            self.skipped_refresh_count += 1

            result = {
                "observation_count":
                    observation_count,

                "status":
                    "SKIPPED",

                "reason":
                    str(exc),

                "selected_model":
                    self.current_model,

                "topsis_score":
                    self.current_score,
            }

            self.history.append(result)

            return result

        # -----------------------------------------------------
        # Update current model
        # -----------------------------------------------------

        self.valid_refresh_count += 1

        self.current_model = (
            ranking.iloc[0]["Model"]
        )

        self.current_score = float(
            ranking.iloc[0]["TOPSIS_Score"]
        )

        # -----------------------------------------------------
        # Store detailed result
        # -----------------------------------------------------

        result = {
            "observation_count":
                observation_count,

            "status":
                "UPDATED",

            "selected_model":
                self.current_model,

            "topsis_score":
                self.current_score,
        }

        # Add ranking information
        for _, row in ranking.iterrows():

            model = row["Model"]

            result[
                f"{model}_score"
            ] = float(
                row["TOPSIS_Score"]
            )

            result[
                f"{model}_rank"
            ] = int(
                row["Rank"]
            )

        self.history.append(result)

        return {
            "status": "UPDATED",
            "observation_count":
                observation_count,
            "selected_model":
                self.current_model,
            "topsis_score":
                self.current_score,
            "metrics":
                metrics_df,
            "ranking":
                ranking,
        }

    # =========================================================
    # GET CURRENT MODEL
    # =========================================================

    def get_current_selection(self):

        return {
            "model":
                self.current_model,

            "topsis_score":
                self.current_score,

            "valid_refreshes":
                self.valid_refresh_count,

            "skipped_refreshes":
                self.skipped_refresh_count,
        }

    # =========================================================
    # SAVE REFRESH HISTORY
    # =========================================================

    def save_history(
        self,
        output_path=None,
    ):

        if output_path is None:

            output_path = (
                OUTPUT_DIR
                / "backend_rolling_topsis_history.csv"
            )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        history_df = pd.DataFrame(
            self.history
        )

        history_df.to_csv(
            output_path,
            index=False
        )

        return output_path


# =============================================================
# TEST WITH GENERATED INPUTS
# =============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("STEP 6B - ROLLING TOPSIS SERVICE TEST")
    print("=" * 70)

    np.random.seed(42)

    service = RollingTOPSISService()

    # ---------------------------------------------------------
    # Create a synthetic 500-observation labeled window.
    #
    # IMPORTANT:
    # These are ONLY test labels/predictions.
    # They are NOT Dataset 2 results.
    # ---------------------------------------------------------

    y_true = np.array(
        [0] * 250
        + [1] * 250
    )

    predictions = {}

    for model_index, model_name in enumerate(
        MODEL_NAMES
    ):

        # Synthetic probabilities
        probabilities = np.random.uniform(
            0.0,
            1.0,
            size=500
        )

        # Synthetic predictions
        model_predictions = (
            probabilities >= 0.5
        ).astype(int)

        predictions[model_name] = {
            "probabilities":
                probabilities,

            "predictions":
                model_predictions,
        }

    # ---------------------------------------------------------
    # Process first refresh
    # ---------------------------------------------------------

    result = service.process_window(
        observation_count=500,
        y_true=y_true,
        predictions=predictions,
    )

    print("\nSTATUS:")
    print(
        result["status"]
    )

    print("\nSELECTED MODEL:")
    print(
        result["selected_model"]
    )

    print("\nTOPSIS SCORE:")
    print(
        f"{result['topsis_score']:.6f}"
    )

    print("\nMETRICS:")
    print(
        result["metrics"].to_string(
            index=False
        )
    )

    print("\nRANKING:")
    print(
        result["ranking"].to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Verify current selection
    # ---------------------------------------------------------

    current = (
        service.get_current_selection()
    )

    print("\nCURRENT SELECTION:")
    print(current)

    assert (
        current["model"]
        in MODEL_NAMES
    )

    assert (
        current["topsis_score"]
        is not None
    )

    # ---------------------------------------------------------
    # Test one-class window
    # ---------------------------------------------------------

    one_class_labels = np.zeros(
        500,
        dtype=int
    )

    skipped = service.process_window(
        observation_count=1000,
        y_true=one_class_labels,
        predictions=predictions,
    )

    print("\nONE-CLASS WINDOW TEST:")
    print(
        skipped["status"]
    )

    assert (
        skipped["status"]
        == "SKIPPED_ONE_CLASS"
    )

    # ---------------------------------------------------------
    # Save test history
    # ---------------------------------------------------------

    output_path = (
        service.save_history(
            OUTPUT_DIR
            / "backend_rolling_topsis_test.csv"
        )
    )

    print(
        "\nTest history saved to:"
    )

    print(output_path)

    print("\n" + "=" * 70)
    print(
        "STEP 6B VERIFIED SUCCESSFULLY"
    )
    print("=" * 70)
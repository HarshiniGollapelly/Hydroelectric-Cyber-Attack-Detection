# ============================================================
# CSV-SPECIFIC RAG RECOMMENDATION SERVICE
# ============================================================

import sys
from pathlib import Path

import pandas as pd


# ------------------------------------------------------------
# PROJECT ROOT
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

OUTPUT_DIR = PROJECT_ROOT / "output"
KB_PATH = (
    PROJECT_ROOT /
    "data" /
    "rag_knowledge_base.csv"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------

REQUIRED_KB_COLUMNS = [
    "category",
    "keyword",
    "condition",
    "description",
    "recommendation",
    "severity",
]


# ============================================================
# RAG SERVICE
# ============================================================

class RAGRecommendationService:

    def __init__(self, csv_path):

        self.csv_path = Path(csv_path)

        if not self.csv_path.is_absolute():
            self.csv_path = (
                PROJECT_ROOT /
                self.csv_path
            )

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"CSV not found: "
                f"{self.csv_path}"
            )

        self.stem = (
            self.csv_path.stem
        )

    # --------------------------------------------------------
    # LOAD KNOWLEDGE BASE
    # --------------------------------------------------------

    def load_knowledge_base(self):

        if not KB_PATH.exists():

            raise FileNotFoundError(
                f"RAG knowledge base not found:\n"
                f"{KB_PATH}"
            )

        kb = pd.read_csv(
            KB_PATH
        )

        missing = [
            c for c in REQUIRED_KB_COLUMNS
            if c not in kb.columns
        ]

        if missing:

            raise ValueError(
                "Knowledge base missing columns: "
                + ", ".join(missing)
            )

        return kb

    # --------------------------------------------------------
    # LOAD CSV-SPECIFIC SHAP
    # --------------------------------------------------------

    def load_shap_results(self):

        top20_path = (
            OUTPUT_DIR /
            f"{self.stem}_shap_top20_features.csv"
        )

        summary_path = (
            OUTPUT_DIR /
            f"{self.stem}_shap_prediction_summary.csv"
        )

        if not top20_path.exists():

            raise FileNotFoundError(
                f"CSV-specific SHAP file not found:\n"
                f"{top20_path}\n\n"
                "Run SHAP first."
            )

        if not summary_path.exists():

            raise FileNotFoundError(
                f"CSV-specific SHAP summary not found:\n"
                f"{summary_path}\n\n"
                "Run SHAP first."
            )

        top20 = pd.read_csv(
            top20_path
        )

        summary = pd.read_csv(
            summary_path
        )

        if len(summary) == 0:

            raise ValueError(
                "SHAP prediction summary is empty."
            )

        return top20, summary

    # --------------------------------------------------------
    # RETRIEVE KNOWLEDGE
    # --------------------------------------------------------

    @staticmethod
    def retrieve(
        top20,
        kb
    ):

        # Convert feature names to lowercase
        features = [
            str(x).lower()
            for x in top20["Feature"].tolist()
        ]

        evidence_rows = []
        retrieved_rows = []

        for _, row in kb.iterrows():

            keyword = str(
                row["keyword"]
            ).lower()

            category = str(
                row["category"]
            ).lower()

            condition = str(
                row["condition"]
            ).lower()

            description = str(
                row["description"]
            ).lower()

            # ------------------------------------------------
            # Deterministic feature matching
            # ------------------------------------------------

            matched_features = []

            for feature in features:

                if (
                    keyword in feature
                    or category in feature
                    or feature in keyword
                    or feature in condition
                    or feature in description
                ):

                    matched_features.append(
                        feature
                    )

            if not matched_features:
                continue

            # Score:
            # number of matched SHAP features
            # weighted by their SHAP ranking.
            score = 0.0

            for feature in matched_features:

                feature_row = top20[
                    top20["Feature"].astype(str)
                    .str.lower()
                    == feature
                ]

                if len(feature_row) > 0:

                    rank = float(
                        feature_row.iloc[0][
                            "Rank"
                        ]
                    )

                    score += (
                        1.0 / rank
                    )

            retrieved = row.to_dict()

            retrieved[
                "matched_features"
            ] = "; ".join(
                matched_features
            )

            retrieved[
                "retrieval_score"
            ] = score

            retrieved_rows.append(
                retrieved
            )

            for feature in matched_features:

                evidence_rows.append({
                    "Feature": feature,
                    "category": row[
                        "category"
                    ],
                    "keyword": row[
                        "keyword"
                    ],
                    "condition": row[
                        "condition"
                    ],
                    "retrieval_score": score,
                })

        if not retrieved_rows:

            return (
                pd.DataFrame(),
                pd.DataFrame()
            )

        retrieved_df = pd.DataFrame(
            retrieved_rows
        )

        retrieved_df = (
            retrieved_df
            .sort_values(
                "retrieval_score",
                ascending=False
            )
            .reset_index(drop=True)
        )

        evidence_df = pd.DataFrame(
            evidence_rows
        )

        return (
            retrieved_df,
            evidence_df
        )

    # --------------------------------------------------------
    # SEVERITY
    # --------------------------------------------------------

    @staticmethod
    def determine_severity(
        prediction,
        retrieved_df
    ):

        # Normal prediction
        if int(prediction) == 0:

            return "Low"

        # Attack prediction
        if retrieved_df.empty:

            return "Medium"

        severities = (
            retrieved_df[
                "severity"
            ]
            .astype(str)
            .str.lower()
            .tolist()
        )

        if "high" in severities:

            return "High"

        if "medium" in severities:

            return "Medium"

        return "Low"

    # --------------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    def generate_recommendations(
        self,
        retrieved_df,
        prediction
    ):

        severity = (
            self.determine_severity(
                prediction,
                retrieved_df
            )
        )

        recommendations = []

        for _, row in retrieved_df.iterrows():

            recommendations.append({
                "category": row[
                    "category"
                ],
                "condition": row[
                    "condition"
                ],
                "recommendation": row[
                    "recommendation"
                ],
                "severity": row[
                    "severity"
                ],
                "retrieval_score": row[
                    "retrieval_score"
                ],
            })

        recommendations_df = pd.DataFrame(
            recommendations
        )

        return (
            severity,
            recommendations_df
        )

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self):

        print("=" * 70)
        print("CSV-SPECIFIC RAG RECOMMENDATION")
        print("=" * 70)

        print(
            f"\nInput CSV: "
            f"{self.csv_path.name}"
        )

        # Load SHAP
        top20, summary = (
            self.load_shap_results()
        )

        # Read model/prediction directly
        # from this CSV's SHAP summary.
        selected_model = str(
            summary.iloc[0][
                "Selected_Model"
            ]
        )

        probability = float(
            summary.iloc[0][
                "Probability"
            ]
        )

        prediction = int(
            summary.iloc[0][
                "Prediction"
            ]
        )

        prediction_label = str(
            summary.iloc[0][
                "Prediction_Label"
            ]
        )

        print(
            f"Selected model : "
            f"{selected_model}"
        )

        print(
            f"Probability    : "
            f"{probability:.6f}"
        )

        print(
            f"Prediction     : "
            f"{prediction_label}"
        )

        # Load KB
        kb = (
            self.load_knowledge_base()
        )

        print(
            f"Knowledge base rows: "
            f"{len(kb)}"
        )

        # Retrieve
        (
            retrieved_df,
            evidence_df
        ) = self.retrieve(
            top20,
            kb
        )

        # Severity + recommendations
        (
            severity,
            recommendations_df
        ) = self.generate_recommendations(
            retrieved_df,
            prediction
        )

        # ----------------------------------------------------
        # Output paths
        # ----------------------------------------------------

        summary_path = (
            OUTPUT_DIR /
            f"{self.stem}_rag_recommendation_summary.csv"
        )

        evidence_path = (
            OUTPUT_DIR /
            f"{self.stem}_rag_evidence_features.csv"
        )

        retrieved_path = (
            OUTPUT_DIR /
            f"{self.stem}_rag_retrieved_knowledge.csv"
        )

        recommendations_path = (
            OUTPUT_DIR /
            f"{self.stem}_rag_recommendations.csv"
        )

        # Summary
        summary_output = pd.DataFrame([
            {
                "CSV": self.csv_path.name,
                "Selected_Model": selected_model,
                "Probability": probability,
                "Prediction": prediction,
                "Prediction_Label": prediction_label,
                "Severity": severity,
                "Retrieved_Evidence_Count":
                    len(retrieved_df),
            }
        ])

        summary_output.to_csv(
            summary_path,
            index=False
        )

        evidence_df.to_csv(
            evidence_path,
            index=False
        )

        retrieved_df.to_csv(
            retrieved_path,
            index=False
        )

        recommendations_df.to_csv(
            recommendations_path,
            index=False
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("RAG RESULT")
        print("=" * 70)

        print(
            f"Model     : {selected_model}"
        )

        print(
            f"Prediction: {prediction_label}"
        )

        print(
            f"Probability: {probability:.6f}"
        )

        print(
            f"Severity  : {severity}"
        )

        print(
            f"Evidence  : {len(retrieved_df)}"
        )

        if not recommendations_df.empty:

            print(
                "\nRecommendations:"
            )

            for _, row in (
                recommendations_df.iterrows()
            ):

                print(
                    f"- [{row['severity']}] "
                    f"{row['recommendation']}"
                )

        else:

            print(
                "\nNo matching RAG evidence "
                "was found in the local knowledge base."
            )

        print("\nSaved:")
        print(summary_path)
        print(evidence_path)
        print(retrieved_path)
        print(recommendations_path)

        print("=" * 70)

        return {
            "selected_model":
                selected_model,

            "probability":
                probability,

            "prediction":
                prediction,

            "severity":
                severity,

            "retrieved":
                retrieved_df,

            "recommendations":
                recommendations_df,
        }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print(
            "Usage:\n"
            "python -u inference\\rag_recommendation.py "
            "data\\dataset2_100k.csv"
        )

        sys.exit(1)

    csv_path = sys.argv[1]

    service = (
        RAGRecommendationService(
            csv_path
        )
    )

    service.run()
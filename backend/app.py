# ============================================================
# HYDRO CYBERSECURITY ASSISTANT - FASTAPI BACKEND
# ============================================================

import os
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="Hydro Cybersecurity Assistant API",
    description="AI-based hydroelectric critical infrastructure cybersecurity analysis API",
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = PROJECT_ROOT / "backend"
INFERENCE_DIR = PROJECT_ROOT / "inference"
OUTPUT_DIR = PROJECT_ROOT / "output"


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "Hydro Cybersecurity Assistant API"
    }


# ============================================================
# HELPER: RUN PYTHON SCRIPT
# ============================================================

def run_python_script(script_path: Path, csv_path: Path):
    """
    Run a project Python script using the current Python interpreter.
    """

    command = [
        sys.executable,
        "-u",
        str(script_path),
        str(csv_path)
    ]

    result = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        print("\n========== SCRIPT ERROR ==========")
        print("SCRIPT:", script_path)
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
        print("==================================\n")

        raise RuntimeError(
            f"Script failed: {script_path.name}\n"
            f"{result.stderr}"
        )

    print("\n========== SCRIPT OUTPUT ==========")
    print(result.stdout)
    print("===================================\n")

    return result.stdout


# ============================================================
# HELPER: READ CSV SAFELY
# ============================================================

def read_csv_file(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required output file not found: {path}"
        )

    return pd.read_csv(path)


# ============================================================
# ANALYZE CSV
# ============================================================

@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):

    # --------------------------------------------------------
    # Validate file
    # --------------------------------------------------------

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )


    # --------------------------------------------------------
    # Create temporary directory
    # --------------------------------------------------------

    temp_dir = Path(
        tempfile.mkdtemp(
            prefix="hydro_csv_"
        )
    )

    try:

        # ----------------------------------------------------
        # Save uploaded CSV
        # ----------------------------------------------------

        csv_path = temp_dir / Path(file.filename).name

        with open(csv_path, "wb") as buffer:
            shutil.copyfileobj(
                file.file,
                buffer
            )

        print("\n")
        print("=" * 70)
        print("HYDRO CYBERSECURITY CSV ANALYSIS")
        print("=" * 70)
        print("Input CSV:", csv_path)
        print("=" * 70)


        # ----------------------------------------------------
        # Determine expected output names
        # ----------------------------------------------------

        stem = csv_path.stem

        metrics_path = OUTPUT_DIR / f"{stem}_metrics.csv"
        topsis_path = OUTPUT_DIR / f"{stem}_topsis.csv"
        predictions_path = OUTPUT_DIR / f"{stem}_predictions.csv"

        shap_importance_path = (
            OUTPUT_DIR /
            f"{stem}_shap_feature_importance.csv"
        )

        shap_top20_path = (
            OUTPUT_DIR /
            f"{stem}_shap_top20_features.csv"
        )

        shap_summary_path = (
            OUTPUT_DIR /
            f"{stem}_shap_prediction_summary.csv"
        )

        rag_summary_path = (
            OUTPUT_DIR /
            f"{stem}_rag_recommendation_summary.csv"
        )

        rag_evidence_path = (
            OUTPUT_DIR /
            f"{stem}_rag_evidence_features.csv"
        )

        rag_retrieved_path = (
            OUTPUT_DIR /
            f"{stem}_rag_retrieved_knowledge.csv"
        )

        rag_recommendations_path = (
            OUTPUT_DIR /
            f"{stem}_rag_recommendations.csv"
        )


        # ----------------------------------------------------
        # 1. CSV-specific TOPSIS
        # ----------------------------------------------------

        print("\n[1/3] Running CSV-specific model evaluation + TOPSIS...")

        csv_topsis_script = (
            BACKEND_DIR /
            "csv_topsis_service.py"
        )

        if not csv_topsis_script.exists():
            raise FileNotFoundError(
                f"Missing script: {csv_topsis_script}"
            )

        run_python_script(
            csv_topsis_script,
            csv_path
        )


        # ----------------------------------------------------
        # Verify TOPSIS outputs
        # ----------------------------------------------------

        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Metrics file was not generated: {metrics_path}"
            )

        if not topsis_path.exists():
            raise FileNotFoundError(
                f"TOPSIS file was not generated: {topsis_path}"
            )

        if not predictions_path.exists():
            raise FileNotFoundError(
                f"Predictions file was not generated: {predictions_path}"
            )


        # ----------------------------------------------------
        # 2. SHAP
        # ----------------------------------------------------

        print("\n[2/3] Running CSV-specific SHAP explanation...")

        shap_script = (
            INFERENCE_DIR /
            "shap_service.py"
        )

        if not shap_script.exists():
            raise FileNotFoundError(
                f"Missing SHAP service: {shap_script}"
            )

        run_python_script(
            shap_script,
            csv_path
        )


        # ----------------------------------------------------
        # Verify SHAP outputs
        # ----------------------------------------------------

        if not shap_top20_path.exists():
            raise FileNotFoundError(
                f"SHAP top-20 file was not generated: "
                f"{shap_top20_path}"
            )

        if not shap_summary_path.exists():
            raise FileNotFoundError(
                f"SHAP summary file was not generated: "
                f"{shap_summary_path}"
            )


        # ----------------------------------------------------
        # 3. RAG
        # ----------------------------------------------------

        print("\n[3/3] Running RAG recommendation service...")

        rag_script = (
            INFERENCE_DIR /
            "rag_recommendation.py"
        )

        if not rag_script.exists():
            raise FileNotFoundError(
                f"Missing RAG service: {rag_script}"
            )

        run_python_script(
            rag_script,
            csv_path
        )


        # ----------------------------------------------------
        # Verify RAG output
        # ----------------------------------------------------

        if not rag_recommendations_path.exists():
            raise FileNotFoundError(
                f"RAG recommendations file was not generated: "
                f"{rag_recommendations_path}"
            )


        # ====================================================
        # READ RESULTS
        # ====================================================

        metrics_df = read_csv_file(
            metrics_path
        )

        topsis_df = read_csv_file(
            topsis_path
        )

        predictions_df = read_csv_file(
            predictions_path
        )

        shap_top20_df = read_csv_file(
            shap_top20_path
        )

        shap_summary_df = read_csv_file(
            shap_summary_path
        )

        rag_recommendations_df = read_csv_file(
            rag_recommendations_path
        )


        # ====================================================
        # SELECT TOPSIS WINNER
        # ====================================================

        if topsis_df.empty:
            raise RuntimeError(
                "TOPSIS result is empty."
            )

        # Sort by Rank if available
        if "Rank" in topsis_df.columns:
            topsis_df = topsis_df.sort_values(
                "Rank",
                ascending=True
            )

        winner_row = topsis_df.iloc[0]

        selected_model = str(
            winner_row["Model"]
        )

        topsis_score = float(
            winner_row["TOPSIS Score"]
        )


        # ====================================================
        # SHAP SUMMARY
        # ====================================================

        prediction = "Unknown"
        probability = None

        if not shap_summary_df.empty:

            shap_row = shap_summary_df.iloc[0]

            if "Prediction" in shap_summary_df.columns:
                prediction = str(
                    shap_row["Prediction"]
                )

            if "Probability" in shap_summary_df.columns:
                probability = float(
                    shap_row["Probability"]
                )


        # ====================================================
        # SEVERITY
        # ====================================================

        severity = "Low"

        # Check if RAG summary computed severity, else apply scientific rule
        if rag_summary_path.exists():
            try:
                rag_summary_df = read_csv_file(rag_summary_path)
                if not rag_summary_df.empty and "Severity" in rag_summary_df.columns:
                    severity = str(rag_summary_df.iloc[0]["Severity"])
            except Exception:
                pass

        if severity == "Low" and not rag_recommendations_df.empty:
            is_attack = str(prediction).lower() == "attack" or str(prediction) == "1"
            if is_attack and "severity" in rag_recommendations_df.columns:
                severities = (
                    rag_recommendations_df["severity"]
                    .dropna()
                    .astype(str)
                    .tolist()
                )
                if "High" in severities:
                    severity = "High"
                elif "Medium" in severities:
                    severity = "Medium"
                else:
                    severity = "Low"

        # ====================================================
        # METRICS
        # ====================================================

        metrics_records = (
            metrics_df
            .replace({pd.NA: None})
            .to_dict(orient="records")
        )


        # ====================================================
        # TOPSIS RANKING
        # ====================================================

        topsis_records = (
            topsis_df
            .replace({pd.NA: None})
            .to_dict(orient="records")
        )


        # ====================================================
        # SHAP FEATURES
        # ====================================================

        shap_records = []

        for _, row in shap_top20_df.iterrows():

            record = {}

            for column in shap_top20_df.columns:

                value = row[column]

                if pd.isna(value):
                    value = None

                elif hasattr(value, "item"):
                    value = value.item()

                record[column] = value

            shap_records.append(record)


        # ====================================================
        # RAG RECOMMENDATIONS
        # ====================================================

        recommendations = []

        for _, row in rag_recommendations_df.iterrows():

            recommendation_text = ""

            severity_value = "Low"

            category_value = None

            condition_value = None

            retrieval_score_value = None

            # ----------------------------------------------
            # IMPORTANT:
            # Use the actual "recommendation" column.
            # Do NOT accidentally return retrieval_score.
            # ----------------------------------------------

            if "recommendation" in rag_recommendations_df.columns:

                recommendation_text = str(
                    row["recommendation"]
                )

            if "severity" in rag_recommendations_df.columns:

                severity_value = str(
                    row["severity"]
                )

            if "category" in rag_recommendations_df.columns:

                category_value = str(
                    row["category"]
                )

            if "condition" in rag_recommendations_df.columns:

                condition_value = str(
                    row["condition"]
                )

            if "retrieval_score" in rag_recommendations_df.columns:

                raw_score = row["retrieval_score"]
                if pd.notna(raw_score):
                    try:
                        retrieval_score_value = round(float(raw_score), 4)
                    except (ValueError, TypeError):
                        retrieval_score_value = str(raw_score)

            recommendations.append(
                {
                    "category": category_value,
                    "condition": condition_value,
                    "severity": severity_value,
                    "recommendation": recommendation_text,
                    "retrieval_score": retrieval_score_value
                }
            )


        # ====================================================
        # FINAL RESPONSE
        # ====================================================

        response = {
            "status": "success",

            "input_file": file.filename,

            "selected_model": selected_model,

            "topsis_score": topsis_score,

            "prediction": prediction,

            "probability": probability,

            "severity": severity,

            "metrics": metrics_records,

            "topsis_ranking": topsis_records,

            "shap_features": shap_records,

            "recommendations": recommendations
        }


        print("\n")
        print("=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)
        print("Input file    :", file.filename)
        print("Selected model:", selected_model)
        print("TOPSIS score  :", topsis_score)
        print("Prediction    :", prediction)
        print("Probability   :", probability)
        print("Severity      :", severity)
        print("=" * 70)


        return response


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except HTTPException:
        raise

    except Exception as e:

        print("\n")
        print("=" * 70)
        print("ANALYSIS FAILED")
        print("=" * 70)
        print(str(e))
        print("=" * 70)

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


    finally:

        # ----------------------------------------------------
        # Remove temporary upload directory
        # ----------------------------------------------------

        try:

            shutil.rmtree(
                temp_dir,
                ignore_errors=True
            )

        except Exception:
            pass


# ============================================================
# RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "backend.app:app",
        host="127.0.0.1",
        port=8080,
        reload=False
    )
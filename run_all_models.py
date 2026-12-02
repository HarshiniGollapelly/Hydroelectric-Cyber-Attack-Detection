"""
run_all_models.py - Master Pipeline for Training, Optimizing, Evaluating and Comparing
all 8 Cybersecurity Detection Models:
1. LSTM
2. LSTM + EO
3. DDPG
4. DDPG + EO
5. LSTM + GRU
6. LSTM + GRU + EO
7. DDPG + GRU
8. DDPG + GRU + EO

Key Features:
- Fully resumable: Saves output/intermediate_results.json and output/final_model_comparison.csv after each model.
- Unbuffered, explicit stage progress logging with timestamps.
- Supports single-model execution mode (e.g., --model LSTM) for verification.
- Generates all required evaluation plots.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.dataset import get_unified_split_data
from src.metrics import print_evaluation_summary
from src.recurrent_models import (
    train_and_eval_lstm,
    train_and_eval_lstm_eo,
    train_and_eval_lstm_gru,
    train_and_eval_lstm_gru_eo,
)
from src.ddpg_models import (
    train_and_eval_ddpg,
    train_and_eval_ddpg_eo,
    train_and_eval_ddpg_gru,
    train_and_eval_ddpg_gru_eo,
)
from src.visualizations import (
    plot_confusion_matrices,
    plot_roc_curves,
    plot_training_curves,
    plot_eo_convergence,
    plot_ddpg_action_distributions,
    plot_final_comparison_barchart,
)


INTERMEDIATE_FILE = "output/intermediate_results.json"
COMPARISON_CSV = "output/final_model_comparison.csv"

MODEL_ORDER = [
    "LSTM",
    "LSTM + EO",
    "DDPG",
    "DDPG + EO",
    "LSTM + GRU",
    "LSTM + GRU + EO",
    "DDPG + GRU",
    "DDPG + GRU + EO",
]


def load_intermediate_results():
    """Load existing results if intermediate checkpoint exists."""
    if os.path.exists(INTERMEDIATE_FILE):
        try:
            with open(INTERMEDIATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Reconstruct numpy confusion matrix if present
            for m, res in data.items():
                if "Confusion Matrix" in res and isinstance(res["Confusion Matrix"], list):
                    res["Confusion Matrix"] = np.array(res["Confusion Matrix"])
            print(f"[RESUME] Loaded {len(data)} completed model(s) from {INTERMEDIATE_FILE}", flush=True)
            return data
        except Exception as e:
            print(f"[WARNING] Could not read {INTERMEDIATE_FILE}: {e}. Starting fresh.", flush=True)
            return {}
    return {}


def save_intermediate_results(all_results):
    """Save serializable results to JSON and update final_model_comparison.csv."""
    os.makedirs("output", exist_ok=True)
    serializable = {}
    for m, res in all_results.items():
        entry = {
            "Model": m,
            "Accuracy": float(res["Accuracy"]),
            "Precision": float(res["Precision"]),
            "Recall": float(res["Recall"]),
            "F1 Score": float(res["F1 Score"]),
            "Specificity": float(res["Specificity"]),
            "MCC": float(res["MCC"]),
            "ROC-AUC": float(res["ROC-AUC"]),
            "TN": int(res["TN"]),
            "FP": int(res["FP"]),
            "FN": int(res["FN"]),
            "TP": int(res["TP"]),
            "Confusion Matrix": res["Confusion Matrix"].tolist() if isinstance(res["Confusion Matrix"], np.ndarray) else res["Confusion Matrix"],
            "Actual Distribution": res.get("Actual Distribution", {}),
            "Predicted Distribution": res.get("Predicted Distribution", {}),
            "training_time_min": res.get("training_time_min", 0.0),
        }
        if "Action Stats" in res:
            entry["Action Stats"] = res["Action Stats"]
        if "Continuous Prediction Stats" in res:
            entry["Continuous Prediction Stats"] = res["Continuous Prediction Stats"]
        if "best_hyperparameters" in res:
            entry["best_hyperparameters"] = res["best_hyperparameters"]
        if "locked_threshold" in res:
            entry["locked_threshold"] = res["locked_threshold"]
        if "validation_fitness" in res:
            entry["validation_fitness"] = res["validation_fitness"]
        serializable[m] = entry

    with open(INTERMEDIATE_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    # Also update CSV comparison
    rows = []
    for m in MODEL_ORDER:
        if m in serializable:
            e = serializable[m]
            rows.append({
                "Model": m,
                "Accuracy": round(e["Accuracy"], 4),
                "Precision": round(e["Precision"], 4),
                "Recall": round(e["Recall"], 4),
                "F1 Score": round(e["F1 Score"], 4),
                "Specificity": round(e["Specificity"], 4),
                "MCC": round(e["MCC"], 4),
                "ROC-AUC": round(e["ROC-AUC"], 4),
                "TN": e["TN"],
                "FP": e["FP"],
                "FN": e["FN"],
                "TP": e["TP"],
            })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(COMPARISON_CSV, index=False)
        print(f"[CHECKPOINT] Updated {COMPARISON_CSV} ({len(rows)}/8 models completed)", flush=True)


def run_pipeline(target_model=None, force_rerun=False):
    start_total_time = time.time()
    os.makedirs("output", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("=" * 80, flush=True)
    print("HYDROELECTRIC POWER PLANT CYBERSECURITY — 8-MODEL BENCHMARK PIPELINE", flush=True)
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("=" * 80, flush=True)

    all_results = load_intermediate_results() if not force_rerun else {}

    # 1. Load Dataset with Unified 80/10/10 Split
    print("\n[DATA] Loading canonical dataset and preparing unified 80/10/10 split...", flush=True)
    data = get_unified_split_data()
    print(f"  Training set   : {data['X_train_scaled'].shape} (Labels: {np.bincount(data['y_train'])})", flush=True)
    print(f"  Validation set : {data['X_val_scaled'].shape} (Labels: {np.bincount(data['y_val'])})", flush=True)
    print(f"  Untouched Test : {data['X_test_scaled'].shape} (Labels: {np.bincount(data['y_test'])})", flush=True)
    print("  Scaler fitted ONLY on training data. Test set untouched.", flush=True)

    histories = {}
    eo_histories = {}
    ddpg_actions = {}

    # Determine models to run
    models_to_run = [target_model] if target_model else MODEL_ORDER

    for idx, model_name in enumerate(models_to_run, start=1):
        total_models = len(models_to_run)
        print("\n" + "=" * 80, flush=True)
        print(f"STAGE {idx}/{total_models}: {model_name}", flush=True)
        print("=" * 80, flush=True)

        if not force_rerun and model_name in all_results:
            print(f"[RESUME] Model '{model_name}' has already been completed!", flush=True)
            print(f"  Loaded Metrics -> Acc: {all_results[model_name]['Accuracy']:.4f} | "
                  f"F1: {all_results[model_name]['F1 Score']:.4f} | "
                  f"ROC-AUC: {all_results[model_name]['ROC-AUC']:.4f}", flush=True)
            print(f"  Skipping retraining for {model_name}.", flush=True)
            continue

        model_start_time = time.time()

        if model_name == "LSTM":
            model, res = train_and_eval_lstm(data, epochs=20, batch_size=128)
            all_results[model_name] = res
            histories[model_name] = res.get("history", {})

        elif model_name == "LSTM + EO":
            model, res = train_and_eval_lstm_eo(
                data, eo_pop=4, eo_iter=2, candidate_epochs=3, final_epochs=12, batch_size=128
            )
            all_results[model_name] = res
            histories[model_name] = res.get("history", {})
            eo_histories[model_name] = res.get("eo_history", [])

        elif model_name == "DDPG":
            agent, res = train_and_eval_ddpg(
                data, timesteps=15000, batch_size=128, lr=0.0003, gamma=0.95, tau=0.005, noise_std=0.152
            )
            all_results[model_name] = res
            ddpg_actions[model_name] = agent.predict_all(data["X_test_scaled"])

        elif model_name == "DDPG + EO":
            agent, res = train_and_eval_ddpg_eo(
                data, eo_pop=5, eo_iter=2, candidate_steps=4000, final_steps=15000, noise_std=0.152
            )
            all_results[model_name] = res
            eo_histories[model_name] = res.get("eo_history", [])
            ddpg_actions[model_name] = agent.predict_all(data["X_test_scaled"])

        elif model_name == "LSTM + GRU":
            model, res = train_and_eval_lstm_gru(data, epochs=12, batch_size=128)
            all_results[model_name] = res
            histories[model_name] = res.get("history", {})

        elif model_name == "LSTM + GRU + EO":
            model, res = train_and_eval_lstm_gru_eo(
                data, eo_pop=4, eo_iter=2, candidate_epochs=3, final_epochs=12, batch_size=128
            )
            all_results[model_name] = res
            histories[model_name] = res.get("history", {})
            eo_histories[model_name] = res.get("eo_history", [])

        elif model_name == "DDPG + GRU":
            agent, res = train_and_eval_ddpg_gru(
                data, n_initial=4, n_gru=4, candidate_steps=4000, final_steps=15000, noise_std=0.152
            )
            all_results[model_name] = res
            ddpg_actions[model_name] = agent.predict_all(data["X_test_scaled"])

        elif model_name == "DDPG + GRU + EO":
            agent, res = train_and_eval_ddpg_gru_eo(
                data, eo_pop=4, eo_iter=2, candidate_steps=4000, final_steps=15000
            )
            all_results[model_name] = res
            eo_histories[model_name] = res.get("eo_history", [])
            ddpg_actions[model_name] = agent.predict_all(data["X_test_seq"])

        else:
            raise ValueError(f"Unknown model name: {model_name}")

        elapsed_min = (time.time() - model_start_time) / 60
        all_results[model_name]["training_time_min"] = round(elapsed_min, 2)

        # Print evaluation summary immediately
        print_evaluation_summary(all_results[model_name])
        print(f"  [{model_name} Total Elapsed: {elapsed_min:.2f} min]", flush=True)

        # Save checkpoint after every single model
        save_intermediate_results(all_results)

    # If all 8 models are present or if at least some results exist, display table
    completed_names = [m for m in MODEL_ORDER if m in all_results]
    print("\n" + "=" * 85, flush=True)
    print(f"CURRENT COMPARISON TABLE ({len(completed_names)}/8 MODELS COMPLETED)", flush=True)
    print("=" * 85, flush=True)
    if os.path.exists(COMPARISON_CSV):
        df_display = pd.read_csv(COMPARISON_CSV)
        print(df_display.to_string(index=False), flush=True)
    print("=" * 85, flush=True)

    # Generate visualizations if all 8 models are done, or if requested
    if len(completed_names) == 8:
        print("\n[VISUALIZATION] All 8 models completed! Generating figures in output/ ...", flush=True)
        try:
            plot_confusion_matrices(all_results, output_dir="output")
            plot_roc_curves(all_results, data["y_test"], output_dir="output")
            plot_training_curves(histories, output_dir="output")
            plot_eo_convergence(eo_histories, output_dir="output")
            plot_ddpg_action_distributions(ddpg_actions, output_dir="output")
            df_final = pd.read_csv(COMPARISON_CSV)
            plot_final_comparison_barchart(df_final, output_dir="output")
            print("[VISUALIZATION] All figures successfully saved to output/.", flush=True)
        except Exception as e:
            print(f"[WARNING] Figure generation encountered: {e}", flush=True)

    total_min = (time.time() - start_total_time) / 60
    print(f"\n[PIPELINE RUN COMPLETED] Total execution time: {total_min:.2f} minutes.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and benchmark hydroelectric cybersecurity models.")
    parser.add_argument("--model", type=str, default=None, help="Specify single model to run (e.g. LSTM)")
    parser.add_argument("--force", action="store_true", help="Force rerun even if intermediate checkpoint exists")
    args = parser.parse_args()

    run_pipeline(target_model=args.model, force_rerun=args.force)

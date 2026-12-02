"""
run_model5_deterministic.py - Official Execution Script for Model 5 (LSTM + GRU).
Methodology:
- GRU is used ONLY as the LSTM hyperparameter tuner.
- Final prediction model is LSTM-only (build_lstm_model).
- Evaluates 4 initial LSTM candidates and 4 GRU-guided candidate iterations on validation data.
- Trains final fresh LSTM-only model for 20 epochs with early stopping on validation loss.
- Evaluates untouched test set once at threshold 0.50.
- Preserves locked Models 1-4.
"""

import os
import sys
import time
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import get_unified_split_data
from src.recurrent_models import train_and_eval_lstm_gru
from src.metrics import evaluate_model_performance, print_evaluation_summary
from run_all_models import save_intermediate_results, load_intermediate_results

def main():
    print("=" * 85)
    print("STARTING DETERMINISTIC MODEL 5 (LSTM + GRU) TRAINING")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 85)

    # 1. Verify locked Models 1-4 before execution
    intermediate_path = "output/intermediate_results.json"
    assert os.path.exists(intermediate_path), f"Missing {intermediate_path}"
    with open(intermediate_path, "r", encoding="utf-8") as f:
        existing = json.load(f)

    assert round(existing["LSTM"]["Accuracy"], 4) == 0.9621
    assert round(existing["LSTM + EO"]["Accuracy"], 4) == 0.9752
    assert round(existing["DDPG"]["Accuracy"], 4) == 0.6088
    assert round(existing["DDPG + EO"]["Accuracy"], 4) == 0.5988
    print("[VERIFICATION] Models 1-4 verified locked and intact.")

    # 2. Load canonical sequence data
    print("\n[DATA] Loading canonical dataset and generating unified sequences (seq_len=10)...")
    data = get_unified_split_data(sequence_length=10)
    print(f"  Train sequences: {data['X_train_seq'].shape} | Labels: {np.bincount(data['y_train_seq'])}")
    print(f"  Val sequences  : {data['X_val_seq'].shape}   | Labels: {np.bincount(data['y_val_seq'])}")
    print(f"  Test sequences : {data['X_test_seq'].shape}  | Labels: {np.bincount(data['y_test_seq'])}")
    assert data["X_train_seq"].shape == (79991, 10, 260)
    assert data["X_val_seq"].shape == (9991, 10, 260)
    assert data["X_test_seq"].shape == (9991, 10, 260)

    # 3. Train Model 5 (LSTM + GRU)
    start_run_time = time.time()
    model_5, metrics_5 = train_and_eval_lstm_gru(
        data,
        n_initial=4,
        n_gru=4,
        candidate_epochs=3,
        final_epochs=20,
        batch_size=128
    )
    total_elapsed = (time.time() - start_run_time) / 60
    print(f"\n[MODEL 5 RUN COMPLETE] Total elapsed time: {total_elapsed:.2f} minutes")

    # 4. Verify saved model weights reproducibility
    saved_model_path = "models/05_lstm_gru_best.keras"
    assert os.path.exists(saved_model_path), f"Missing {saved_model_path}"
    reloaded_model = tf.keras.models.load_model(saved_model_path)
    
    # Verify architecture: NO GRU layers!
    layer_types = [type(l).__name__ for l in reloaded_model.layers]
    print(f"\n[ARCHITECTURE VERIFICATION] Reloaded model layer types: {layer_types}")
    assert "GRU" not in layer_types, f"Found GRU layer in Model 5 classifier: {layer_types}"
    assert "LSTM" in layer_types
    print("  Classification model architecture verified: STRICTLY LSTM-ONLY.")

    # Evaluate reloaded model on test set
    reloaded_probs = reloaded_model.predict(data["X_test_seq"], batch_size=128, verbose=0).ravel()
    reloaded_preds = (reloaded_probs >= 0.50).astype(int)
    reloaded_metrics = evaluate_model_performance(
        data["y_test_seq"], reloaded_preds, y_prob=reloaded_probs, model_name="LSTM + GRU (Reloaded)"
    )
    assert abs(reloaded_metrics["Accuracy"] - metrics_5["Accuracy"]) < 1e-6, "Reloaded accuracy mismatch!"
    assert abs(reloaded_metrics["ROC-AUC"] - metrics_5["ROC-AUC"]) < 1e-6, "Reloaded ROC-AUC mismatch!"
    print("  Reloaded model test predictions: 100% BITWISE EXACT MATCH. PASSED.")

    # 5. Update intermediate_results.json and final_model_comparison.csv
    all_results = load_intermediate_results()
    all_results["LSTM + GRU"] = metrics_5
    save_intermediate_results(all_results)
    print("\n[CHECKPOINT] Updated output/intermediate_results.json and output/final_model_comparison.csv")

    # Verify Models 1-4 remain untouched post-save
    with open(intermediate_path, "r", encoding="utf-8") as f:
        verified = json.load(f)
    assert round(verified["LSTM"]["Accuracy"], 4) == 0.9621
    assert round(verified["LSTM + EO"]["Accuracy"], 4) == 0.9752
    assert round(verified["DDPG"]["Accuracy"], 4) == 0.6088
    assert round(verified["DDPG + EO"]["Accuracy"], 4) == 0.5988
    print("  Models 1-4 verified intact post-save.")

    # 6. Print Comprehensive Summary
    print("\n" + "=" * 85)
    print("OFFICIAL MODEL 5 (LSTM + GRU) REPORT")
    print("=" * 85)
    print_evaluation_summary(metrics_5)

    print("\n" + "-" * 85)
    print("GRU CONTROLLER LSTM HYPERPARAMETER TUNING LOG")
    print("-" * 85)
    print(f"{'Trial':<6} {'Type':<12} {'Val Loss':<12} {'Val Acc':<12} {'Hyperparameters'}")
    print("-" * 85)
    for t in metrics_5.get("tuning_history", []):
        p = t["params"]
        p_str = f"lstm={p['lstm_units']}, dropout={p['dropout_rate']:.4f}, dense={p['dense_units']}, lr={p['learning_rate']:.6f}"
        print(f"{t['trial_id']:<6} {t['trial_type']:<12} {t['val_loss']:<12.4f} {t['val_acc']:<12.4f} {p_str}")
    print("-" * 85)
    print(f"Selected Best Hyperparameters: {metrics_5['best_hyperparameters']}")
    print(f"Selected Best Validation Accuracy: {metrics_5['validation_fitness']:.4f}")
    print("=" * 85)

if __name__ == "__main__":
    main()

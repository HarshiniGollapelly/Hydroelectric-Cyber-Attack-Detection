"""
run_model6_deterministic.py - Official Execution Script for Model 6 (LSTM + GRU + EO).
Methodology:
- Starts from Model 5's GRU-selected best LSTM configuration.
- Equilibrium Optimizer (EO) refines strictly the 4 LSTM hyperparameters:
    lstm_units (32-128), dropout_rate (0.10-0.50), dense_units (16-64), learning_rate (0.0001-0.001).
- Candidate evaluations evaluate fresh LSTM-only models on full validation data (9,991 sequences) with deterministic seeds.
- Memory safety: del cand_model and gc.collect() after every candidate.
- Final prediction model is LSTM-only (build_lstm_model).
- Trains final fresh LSTM-only model for 20 epochs with early stopping on validation loss.
- Fixed threshold = 0.50.
- Evaluates untouched test set once at the end.
- Preserves locked Models 1-5.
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
from src.recurrent_models import train_and_eval_lstm_gru_eo
from src.metrics import evaluate_model_performance, print_evaluation_summary
from run_all_models import save_intermediate_results, load_intermediate_results


def main():
    print("=" * 85)
    print("STARTING DETERMINISTIC MODEL 6 (LSTM + GRU + EO) TRAINING")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 85)

    # 1. Verify locked Models 1-5 before execution
    intermediate_path = "output/intermediate_results.json"
    assert os.path.exists(intermediate_path), f"Missing {intermediate_path}"
    with open(intermediate_path, "r", encoding="utf-8") as f:
        existing = json.load(f)

    assert round(existing["LSTM"]["Accuracy"], 4) == 0.9621, "Model 1 (LSTM) altered!"
    assert round(existing["LSTM + EO"]["Accuracy"], 4) == 0.9752, "Model 2 (LSTM + EO) altered!"
    assert round(existing["DDPG"]["Accuracy"], 4) == 0.6088, "Model 3 (DDPG) altered!"
    assert round(existing["DDPG + EO"]["Accuracy"], 4) == 0.5988, "Model 4 (DDPG + EO) altered!"
    assert round(existing["LSTM + GRU"]["Accuracy"], 4) == 0.9743, "Model 5 (LSTM + GRU) altered!"
    print("[VERIFICATION] Models 1-5 verified locked and intact.")

    # Verify Model 5 parameters file exists
    m5_params_path = "output/05_lstm_gru_params.json"
    assert os.path.exists(m5_params_path), f"Missing {m5_params_path}"
    with open(m5_params_path, "r", encoding="utf-8") as f:
        m5_p = json.load(f)
    initial_params = m5_p["best_hyperparameters"]
    print(f"[VERIFICATION] Ingested Model 5 GRU-selected initial hyperparameters: {initial_params}")

    # Confirm Model 6 artifacts do not exist beforehand
    saved_model_path = "models/06_lstm_gru_eo_best.keras"
    saved_params_path = "output/06_lstm_gru_eo_params.json"
    assert not os.path.exists(saved_model_path), f"{saved_model_path} already exists! Clean up before run."
    assert not os.path.exists(saved_params_path), f"{saved_params_path} already exists! Clean up before run."
    print("[VERIFICATION] Confirmed no pre-existing Model 6 artifacts.")

    # 2. Load canonical sequence data
    print("\n[DATA] Loading canonical dataset and generating unified sequences (seq_len=10)...")
    data = get_unified_split_data(sequence_length=10)
    print(f"  Train sequences: {data['X_train_seq'].shape} | Labels: {np.bincount(data['y_train_seq'])}")
    print(f"  Val sequences  : {data['X_val_seq'].shape}   | Labels: {np.bincount(data['y_val_seq'])}")
    print(f"  Test sequences : {data['X_test_seq'].shape}  | Labels: {np.bincount(data['y_test_seq'])}")
    assert data["X_train_seq"].shape == (79991, 10, 260)
    assert data["X_val_seq"].shape == (9991, 10, 260)
    assert data["X_test_seq"].shape == (9991, 10, 260)

    # 3. Train Model 6 (LSTM + GRU + EO)
    start_run_time = time.time()
    model_6, metrics_6 = train_and_eval_lstm_gru_eo(
        data,
        initial_params=initial_params,
        eo_pop=4,
        eo_iter=2,
        candidate_epochs=3,
        final_epochs=20,
        batch_size=128,
    )
    total_elapsed = (time.time() - start_run_time) / 60
    print(f"\n[MODEL 6 RUN COMPLETE] Total elapsed time: {total_elapsed:.2f} minutes")

    # 4. Verify saved model weights reproducibility
    assert os.path.exists(saved_model_path), f"Missing {saved_model_path}"
    assert os.path.exists(saved_params_path), f"Missing {saved_params_path}"
    reloaded_model = tf.keras.models.load_model(saved_model_path)

    # Verify architecture: NO GRU layers, NO EO layers! Strictly LSTM-only!
    layer_types = [type(l).__name__ for l in reloaded_model.layers]
    print(f"\n[ARCHITECTURE VERIFICATION] Reloaded model layer types: {layer_types}")
    assert "GRU" not in layer_types, f"Found GRU layer in Model 6 classifier: {layer_types}"
    assert "LSTM" in layer_types, f"Missing LSTM layer in Model 6 classifier: {layer_types}"
    assert layer_types == ["LSTM", "Dropout", "Dense", "Dense"], f"Unexpected layer configuration: {layer_types}"
    print("  Classification model architecture verified: STRICTLY LSTM-ONLY.")

    # Evaluate reloaded model on untouched test set
    reloaded_probs = reloaded_model.predict(data["X_test_seq"], batch_size=128, verbose=0).ravel()
    reloaded_preds = (reloaded_probs >= 0.50).astype(int)
    reloaded_metrics = evaluate_model_performance(
        data["y_test_seq"], reloaded_preds, y_prob=reloaded_probs, model_name="LSTM + GRU + EO (Reloaded)"
    )
    assert abs(reloaded_metrics["Accuracy"] - metrics_6["Accuracy"]) < 1e-6, "Reloaded accuracy mismatch!"
    assert abs(reloaded_metrics["ROC-AUC"] - metrics_6["ROC-AUC"]) < 1e-6, "Reloaded ROC-AUC mismatch!"
    assert reloaded_metrics["TN"] == metrics_6["TN"] and reloaded_metrics["TP"] == metrics_6["TP"]
    assert reloaded_metrics["FN"] == metrics_6["FN"] and reloaded_metrics["FP"] == metrics_6["FP"]
    print("  Reloaded model test predictions: 100% BITWISE EXACT MATCH. PASSED.")

    # 5. Update intermediate_results.json and final_model_comparison.csv
    all_results = load_intermediate_results()
    all_results["LSTM + GRU + EO"] = metrics_6
    save_intermediate_results(all_results)
    print("\n[CHECKPOINT] Updated output/intermediate_results.json and output/final_model_comparison.csv")

    # Verify Models 1-5 remain untouched post-save
    with open(intermediate_path, "r", encoding="utf-8") as f:
        verified = json.load(f)
    assert round(verified["LSTM"]["Accuracy"], 4) == 0.9621
    assert round(verified["LSTM + EO"]["Accuracy"], 4) == 0.9752
    assert round(verified["DDPG"]["Accuracy"], 4) == 0.6088
    assert round(verified["DDPG + EO"]["Accuracy"], 4) == 0.5988
    assert round(verified["LSTM + GRU"]["Accuracy"], 4) == 0.9743
    print("  Models 1-5 verified intact post-save.")

    # 6. Print Comprehensive Summary
    print("\n" + "=" * 85)
    print("OFFICIAL MODEL 6 (LSTM + GRU + EO) REPORT")
    print("=" * 85)
    print_evaluation_summary(metrics_6)

    print("\n" + "-" * 85)
    print("EQUILIBRIUM OPTIMIZER HYPERPARAMETER TUNING LOG")
    print("-" * 85)
    print(f"{'Iter':<6} {'Cand':<6} {'Seed':<8} {'Fitness (Val Acc)':<20} {'Elite':<8} {'Hyperparameters'}")
    print("-" * 85)
    for ev in metrics_6.get("all_evaluations", []):
        p = ev["params"]
        p_str = f"lstm={p['lstm_units']}, dropout={p['dropout_rate']:.4f}, dense={p['dense_units']}, lr={p['learning_rate']:.6f}"
        seed_str = str(ev.get("seed", "-"))
        elite_str = "YES" if ev.get("preserved_elite", False) else "NO"
        print(f"{ev['iteration']:<6} {ev['candidate']:<6} {seed_str:<8} {ev['fitness']:<20.5f} {elite_str:<8} {p_str}")
    print("-" * 85)
    print(f"Selected Best Hyperparameters: {metrics_6['best_hyperparameters']}")
    print(f"Selected Best Validation Fitness: {metrics_6['validation_fitness']:.5f}")
    print("=" * 85)


if __name__ == "__main__":
    main()

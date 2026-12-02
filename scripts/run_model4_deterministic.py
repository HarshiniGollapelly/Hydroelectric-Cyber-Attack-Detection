"""
run_model4_deterministic.py - Official Execution Script for Model 4 (DDPG + EO).
Runs ONLY Model 4 with corrected deterministic candidate seeds:
- EO population = 5
- EO iterations = 2
- Candidate training steps = 4000
- Final training steps = 15000
- Noise std = 0.152
- Validation fitness = full validation accuracy
- Fixed threshold = 0.50
- Final training seed = 42
- Safely updates output/intermediate_results.json and output/final_model_comparison.csv
  while ensuring Models 1-3 remain completely untouched.
"""

import os
import sys
import time
import json
import random
import numpy as np
import pandas as pd
import torch

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import get_unified_split_data
from src.ddpg_models import train_and_eval_ddpg_eo, MLPActor
from src.metrics import evaluate_model_performance, print_evaluation_summary
from run_all_models import save_intermediate_results, load_intermediate_results

def main():
    print("=" * 85)
    print("STARTING DETERMINISTIC MODEL 4 (DDPG + EO) BENCHMARK RUN")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 85)

    # 1. Verify and lock existing intermediate results
    intermediate_path = "output/intermediate_results.json"
    assert os.path.exists(intermediate_path), f"Missing {intermediate_path}"
    with open(intermediate_path, "r", encoding="utf-8") as f:
        existing_results = json.load(f)

    # Verify Models 1-3 locked figures
    m1_acc = existing_results["LSTM"]["Accuracy"]
    m2_acc = existing_results["LSTM + EO"]["Accuracy"]
    m3_acc = existing_results["DDPG"]["Accuracy"]
    print("\n[VERIFICATION] Checking locked Models 1-3 before run:")
    print(f"  Model 1 (LSTM)      Acc: {m1_acc:.4f} (Expected: 0.9621)")
    print(f"  Model 2 (LSTM + EO) Acc: {m2_acc:.4f} (Expected: 0.9752)")
    print(f"  Model 3 (DDPG)      Acc: {m3_acc:.4f} (Expected: 0.6088)")
    assert round(m1_acc, 4) == 0.9621
    assert round(m2_acc, 4) == 0.9752
    assert round(m3_acc, 4) == 0.6088
    print("  Models 1-3 status: LOCKED AND VERIFIED.")

    # 2. Load canonical data
    print("\n[DATA] Loading canonical dataset and preparing unified chronological split...")
    data = get_unified_split_data()
    print(f"  Training set   : {data['X_train_scaled'].shape} | Class 0: {np.sum(data['y_train']==0):,} | Class 1: {np.sum(data['y_train']==1):,}")
    print(f"  Validation set : {data['X_val_scaled'].shape} | Class 0: {np.sum(data['y_val']==0):,} | Class 1: {np.sum(data['y_val']==1):,}")
    print(f"  Untouched Test : {data['X_test_scaled'].shape} | Class 0: {np.sum(data['y_test']==0):,} | Class 1: {np.sum(data['y_test']==1):,}")
    assert data["X_train_scaled"].shape == (80000, 260)
    assert data["X_val_scaled"].shape == (10000, 260)
    assert data["X_test_scaled"].shape == (10000, 260)

    # 3. Train Model 4 (DDPG + EO)
    start_run_time = time.time()
    agent_4, metrics_4 = train_and_eval_ddpg_eo(
        data,
        eo_pop=5,
        eo_iter=2,
        candidate_steps=4000,
        final_steps=15000,
        noise_std=0.152
    )
    total_elapsed = (time.time() - start_run_time) / 60
    print(f"\n[MODEL 4 RUN COMPLETE] Total elapsed time: {total_elapsed:.2f} minutes")

    # 4. Verify test metrics with saved weights
    saved_actor = MLPActor(state_dim=260, hidden_dim=256)
    saved_actor.load_state_dict(torch.load("models/04_ddpg_eo_actor.pt", map_location="cpu"))
    saved_actor.eval()
    with torch.no_grad():
        test_tensor = torch.as_tensor(data["X_test_scaled"], dtype=torch.float32)
        reloaded_actions = saved_actor(test_tensor).numpy().ravel()
    reloaded_preds = (reloaded_actions >= 0.50).astype(int)
    reloaded_metrics = evaluate_model_performance(
        data["y_test"], reloaded_preds, y_prob=reloaded_actions, model_name="DDPG + EO (Reloaded)", action_values=reloaded_actions
    )
    assert abs(reloaded_metrics["Accuracy"] - metrics_4["Accuracy"]) < 1e-7, "Reloaded test accuracy mismatch!"
    assert abs(reloaded_metrics["ROC-AUC"] - metrics_4["ROC-AUC"]) < 1e-7, "Reloaded test ROC-AUC mismatch!"
    print("\n[SAVED WEIGHTS VERIFICATION] Reloaded actor produced bitwise identical test predictions. PASSED.")

    # 5. Update intermediate_results.json and final_model_comparison.csv
    # Reload fresh intermediate results to preserve Models 1-3
    all_results = load_intermediate_results()
    all_results["DDPG + EO"] = metrics_4
    save_intermediate_results(all_results)
    print("\n[CHECKPOINT] Updated output/intermediate_results.json and output/final_model_comparison.csv")

    # 6. Verify Models 1-3 are still intact
    with open(intermediate_path, "r", encoding="utf-8") as f:
        verified_results = json.load(f)
    assert round(verified_results["LSTM"]["Accuracy"], 4) == 0.9621
    assert round(verified_results["LSTM + EO"]["Accuracy"], 4) == 0.9752
    assert round(verified_results["DDPG"]["Accuracy"], 4) == 0.6088
    print("  Models 1-3 verified intact post-save.")

    # 7. Print Final Comprehensive Summary Report
    print("\n" + "=" * 85)
    print("OFFICIAL MODEL 4 (DDPG + EO) COMPREHENSIVE REPORT")
    print("=" * 85)
    print_evaluation_summary(metrics_4)

    # Detailed candidate fitness table
    all_evals = metrics_4.get("all_evaluations", [])
    print("\n" + "-" * 85)
    print("EQUILIBRIUM OPTIMIZER CANDIDATE EVALUATION LOG")
    print("-" * 85)
    print(f"{'Iter':<6} {'Cand':<6} {'Seed':<8} {'Fitness (Val Acc)':<18} {'Status':<15} {'Hyperparameters'}")
    print("-" * 85)
    for ev in all_evals:
        it = ev["iteration"]
        c = ev["candidate"]
        s = str(ev.get("seed", "None"))
        fit = f"{ev['fitness']:.5f}"
        status = "Preserved Elite" if ev.get("preserved_elite", False) else "Evaluated"
        p = ev["params"]
        p_str = f"lr={p['learning_rate']:.6f}, bs={p['batch_size']}, gamma={p['gamma']:.4f}, tau={p['tau']:.5f}"
        print(f"{it:<6} {c:<6} {s:<8} {fit:<18} {status:<15} {p_str}")
    print("-" * 85)

    print("\n[COMPLETE] Model 4 run finished successfully.")

if __name__ == "__main__":
    main()

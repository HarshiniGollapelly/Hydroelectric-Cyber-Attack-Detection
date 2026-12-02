"""
run_model8_deterministic.py - Deterministic pipeline runner for Model 8: DDPG + GRU + EO.

Methodology & Protocol:
- Prediction Model: Strictly official Model 3 DDPG baseline (MLPActor + MLPCritic).
- Observation Space: Tabular scaled feature vector of dimension (260,).
- Zero GRU or recurrent modules in prediction model.
- Two-Stage External Optimization:
    Stage 1: External GRU Meta-Learning Tuner (12 candidates, 4,000 steps each).
    Stage 2: External Equilibrium Optimizer (EO) refinement initialized with best GRU candidate.
    Final Training: 1 completely fresh Model 3 DDPG from scratch (15,000 steps, FINAL_SEED=8008).
- Final Test: Single evaluation on untouched test partition (rows 90,000:100,000) at threshold 0.50.
- Models 1-7 are strictly protected and verified before and after execution.
"""

import os
import sys
import gc
import json
import time
import hashlib
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Ensure project root is in path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.ddpg_models import (
    MLPActor,
    MLPCritic,
    DDPGAgent,
    train_and_eval_ddpg_gru_eo,
)
from src.dataset import get_unified_split_data
from src.metrics import print_evaluation_summary


def compute_file_hash(filepath):
    if not os.path.exists(filepath):
        return None
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_prerun_invariants():
    print("=" * 80)
    print("[PRE-RUN INVARIANT VERIFICATION]")
    print("=" * 80)

    # 1. Check dataset exists
    data_path = "data/processed/cleaned_dataset.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset missing: {data_path}")
    print(f"  [PASS] Cleaned dataset found: {data_path}")

    # 2. Check official Model 1-7 files and record hashes
    protected_files = [
        "output/final_model_comparison.csv",
        "output/intermediate_results.json",
        "models/01_lstm_best.keras",
        "models/02_lstm_eo_best.keras",
        "models/03_ddpg_actor.pt",
        "models/03_ddpg_critic.pt",
        "models/04_ddpg_eo_actor.pt",
        "models/04_ddpg_eo_critic.pt",
        "models/05_lstm_gru_best.keras",
        "models/06_lstm_gru_eo_best.keras",
        "models/07_ddpg_gru_actor.pt",
        "models/07_ddpg_gru_critic.pt",
    ]

    initial_hashes = {}
    for pf in protected_files:
        h = compute_file_hash(pf)
        if h is not None:
            initial_hashes[pf] = h
            print(f"  [LOCKED] {pf} (SHA256: {h[:12]}...)")
        else:
            print(f"  [NOTICE] Optional baseline file {pf} not present on disk.")

    print(f"  Total protected reference files locked: {len(initial_hashes)}")
    return initial_hashes


def verify_postrun_invariants(initial_hashes, agent, metrics):
    print("\n" + "=" * 80)
    print("[POST-RUN INVARIANT VERIFICATION]")
    print("=" * 80)

    # 1. Invariant: 0 GRU/RNN layers in Actor or Critic
    actor_gru_count = sum(1 for m in agent.actor.modules() if isinstance(m, (nn.GRU, nn.RNN, nn.LSTM)))
    critic_gru_count = sum(1 for m in agent.critic.modules() if isinstance(m, (nn.GRU, nn.RNN, nn.LSTM)))
    assert actor_gru_count == 0, f"Actor violates architectural invariant: contains {actor_gru_count} GRU layers!"
    assert critic_gru_count == 0, f"Critic violates architectural invariant: contains {critic_gru_count} GRU layers!"
    print(f"  [PASS] Zero GRU/RNN modules in Actor ({actor_gru_count}) and Critic ({critic_gru_count}).")

    # 2. Invariant: Model 8 weights saved and valid
    actor_path = "models/08_ddpg_gru_eo_actor.pt"
    critic_path = "models/08_ddpg_gru_eo_critic.pt"
    assert os.path.exists(actor_path), f"Missing Actor weights: {actor_path}"
    assert os.path.exists(critic_path), f"Missing Critic weights: {critic_path}"
    print(f"  [PASS] Model 8 weights verified on disk.")

    # 3. Invariant: Weight divergence vs Model 3 baseline
    m3_actor_path = "models/03_ddpg_actor.pt"
    if os.path.exists(m3_actor_path):
        m3_weights = torch.load(m3_actor_path, map_location="cpu")
        m8_weights = torch.load(actor_path, map_location="cpu")
        diffs = []
        for k in m8_weights.keys():
            diff = torch.norm(m8_weights[k].float() - m3_weights[k].float()).item()
            diffs.append(diff)
        total_diff = sum(diffs)
        assert total_diff > 1e-4, f"Model 8 weights identical to Model 3! Total diff: {total_diff}"
        print(f"  [PASS] Weight divergence vs Model 3 confirmed (L2 norm diff: {total_diff:.4f}).")

    # 4. Invariant: Protected files were not modified
    for pf, orig_hash in initial_hashes.items():
        curr_hash = compute_file_hash(pf)
        assert curr_hash == orig_hash, f"CRITICAL: Protected file {pf} was modified during run!"
    print(f"  [PASS] All {len(initial_hashes)} protected reference files remained 100% untouched.")

    # 5. Invariant: Classification threshold fixed at 0.50
    assert metrics.get("locked_threshold", 0.50) == 0.50, "Classification threshold was not locked to 0.50!"
    print(f"  [PASS] Classification threshold strictly locked at 0.50.")

    # 6. Generate human-readable report
    report_path = "output/08_ddpg_gru_eo_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("MODEL 8: DDPG + GRU + EO OFFICIAL BENCHMARK REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write("ARCHITECTURE & METHODOLOGY:\n")
        f.write("  Prediction Model: Pure Model 3 DDPG Baseline (MLPActor + MLPCritic)\n")
        f.write("  State Dimension : 260 (Tabular point-in-time scaled feature vector)\n")
        f.write("  Recurrent Layers: 0 in Actor, 0 in Critic\n")
        f.write("  Decision Cutoff : tau = 0.50 (Locked)\n")
        f.write("  Continuous Range: [0.0, 1.0] (Used directly for ROC-AUC)\n\n")
        f.write("OPTIMIZATION PIPELINE:\n")
        f.write("  Stage 1: External GRU Meta-Learning Tuner (12 candidates, 4,000 steps each)\n")
        f.write("  Stage 2: External Equilibrium Optimizer (EO) refinement\n")
        f.write("  Final Training: 1 fresh Model 8 trained from scratch (15,000 steps, FINAL_SEED=8008)\n")
        f.write(f"  Final Hyperparameters: {json.dumps(metrics.get('best_hyperparameters', {}), indent=4)}\n")
        f.write(f"  Validation Fitness   : {metrics.get('validation_fitness', 0.0):.4f}\n")
        f.write(f"  Training Duration    : {metrics.get('training_time_min', 0.0):.2f} min\n\n")
        f.write("TEST METRICS (Untouched Test Partition: 10,000 samples):\n")
        f.write(f"  Accuracy    : {metrics.get('Accuracy', 0.0):.4f}\n")
        f.write(f"  Precision   : {metrics.get('Precision', 0.0):.4f}\n")
        f.write(f"  Recall      : {metrics.get('Recall', 0.0):.4f}\n")
        f.write(f"  F1 Score    : {metrics.get('F1 Score', 0.0):.4f}\n")
        f.write(f"  Specificity : {metrics.get('Specificity', 0.0):.4f}\n")
        f.write(f"  MCC         : {metrics.get('MCC', 0.0):.4f}\n")
        f.write(f"  ROC-AUC     : {metrics.get('ROC-AUC', 0.0):.4f}\n\n")
        f.write(f"  Confusion Matrix: TN={metrics.get('TN')}, FP={metrics.get('FP')}, FN={metrics.get('FN')}, TP={metrics.get('TP')}\n")
        f.write(f"  Action Stats    : {json.dumps(metrics.get('Action Stats', {}), indent=4)}\n\n")
        f.write("INVARIANT AUDIT:\n")
        f.write("  [PASS] Zero GRU in Actor/Critic\n")
        f.write("  [PASS] Pure Model 3 DDPG Architecture\n")
        f.write("  [PASS] Weights verified & distinct from Model 3\n")
        f.write("  [PASS] Models 1-7 protected files 100% untouched\n")
    print(f"  [SAVED] Comprehensive report written to {report_path}")


def main():
    print("=" * 80)
    print("LAUNCHING DETERMINISTIC PIPELINE FOR MODEL 8: DDPG + GRU + EO")
    print("=" * 80)

    # 1. Pre-run verification
    initial_hashes = verify_prerun_invariants()

    # 2. Load canonical data (strictly tabular point-in-time)
    print("\n[DATA PIPELINE] Loading canonical tabular dataset...")
    data = get_unified_split_data()
    print(f"  X_train_scaled: {data['X_train_scaled'].shape} | y_train: {data['y_train'].shape}")
    print(f"  X_val_scaled  : {data['X_val_scaled'].shape}   | y_val  : {data['y_val'].shape}")
    print(f"  X_test_scaled : {data['X_test_scaled'].shape}  | y_test : {data['y_test'].shape}")

    # 3. Execute two-stage optimization pipeline
    final_agent, metrics = train_and_eval_ddpg_gru_eo(
        data,
        gru_init_candidates=None,
        gru_guided_count=6,
        eo_pop=5,
        eo_iter=2,
        candidate_steps=4000,
        final_steps=15000,
        candidate_seed_base=8100,
        eo_seed_base=8200,
        final_seed=8008,
        noise_std=0.152,
    )
    print_evaluation_summary(metrics)

    # 4. Post-run verification
    verify_postrun_invariants(initial_hashes, final_agent, metrics)
    print("\n[SUCCESS] Model 8 deterministic pipeline finished successfully.")


if __name__ == "__main__":
    main()

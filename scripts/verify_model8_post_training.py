"""
verify_model8_post_training.py - Comprehensive post-training verification suite for Model 8.

Verifies:
1. Reloadability and exact reproducibility of saved Model 8 weights.
2. Architecture invariant: 0 recurrent / GRU / RNN / LSTM modules in Actor and Critic.
3. Integrity of Models 1-7 weights and metrics.
4. Safe update of output/intermediate_results.json and output/final_model_comparison.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import get_unified_split_data
from src.ddpg_models import MLPActor, MLPCritic
from src.metrics import evaluate_model_performance
from run_all_models import MODEL_ORDER, COMPARISON_CSV, INTERMEDIATE_FILE


def main():
    print("=" * 80)
    print("MODEL 8 POST-TRAINING VERIFICATION & AUDIT SUITE")
    print("=" * 80)

    # -------------------------------------------------------------
    # 1. Verify Architecture Invariants
    # -------------------------------------------------------------
    print("\n[CHECK 1] Verifying Actor & Critic Architecture Invariants...")
    actor = MLPActor(state_dim=260, hidden_dim=256)
    critic = MLPCritic(state_dim=260, hidden_dim=256)

    actor_modules = [type(m).__name__ for m in actor.modules()]
    critic_modules = [type(m).__name__ for m in critic.modules()]

    for forbidden in ["GRU", "LSTM", "RNN"]:
        assert not any(forbidden in m for m in actor_modules), f"Forbidden module {forbidden} in Actor!"
        assert not any(forbidden in m for m in critic_modules), f"Forbidden module {forbidden} in Critic!"

    print("  [PASS] Actor and Critic contain strictly ZERO recurrent/GRU/LSTM modules.")

    # -------------------------------------------------------------
    # 2. Verify Saved Weights Exist & Reload Reproducibility
    # -------------------------------------------------------------
    print("\n[CHECK 2] Verifying Model 8 Weights Reload & Test Reproducibility...")
    actor_path = "models/08_ddpg_gru_eo_actor.pt"
    critic_path = "models/08_ddpg_gru_eo_critic.pt"
    assert os.path.exists(actor_path), f"Missing {actor_path}"
    assert os.path.exists(critic_path), f"Missing {critic_path}"

    state_dict = torch.load(actor_path, map_location="cpu", weights_only=True)
    actor.load_state_dict(state_dict)
    actor.eval()

    data = get_unified_split_data()
    with torch.no_grad():
        test_tensor = torch.as_tensor(data["X_test_scaled"], dtype=torch.float32)
        reloaded_actions = actor(test_tensor).numpy().ravel()

    reloaded_preds = (reloaded_actions >= 0.50).astype(int)

    reloaded_metrics = evaluate_model_performance(
        data["y_test"], reloaded_preds, y_prob=reloaded_actions, model_name="DDPG + GRU + EO (Reloaded)", action_values=reloaded_actions
    )

    with open("output/08_ddpg_gru_eo_results.json", "r", encoding="utf-8") as f:
        saved_results = json.load(f)

    for metric_name in ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "MCC", "ROC-AUC"]:
        saved_val = round(saved_results[metric_name], 4)
        reloaded_val = round(reloaded_metrics[metric_name], 4)
        assert saved_val == reloaded_val, f"Mismatch in {metric_name}: saved={saved_val}, reloaded={reloaded_val}"
        print(f"  [PASS] {metric_name:<12}: Saved = {saved_val:.4f} | Reloaded = {reloaded_val:.4f} (Identical)")

    # -------------------------------------------------------------
    # 3. Verify Models 1-7 Weights & Historical Metrics
    # -------------------------------------------------------------
    print("\n[CHECK 3] Verifying Models 1-7 Protected Files & Results...")
    m1_7_weights = [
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
    for wf in m1_7_weights:
        assert os.path.exists(wf), f"Missing protected weights file: {wf}"
        assert os.path.getsize(wf) > 1000, f"Corrupted or empty weights file: {wf}"
        print(f"  [LOCKED] {wf} ({os.path.getsize(wf):,} bytes)")

    expected_acc = {
        "LSTM": 0.9621,
        "LSTM + EO": 0.9752,
        "DDPG": 0.6088,
        "DDPG + EO": 0.5988,
        "LSTM + GRU": 0.9743,
        "LSTM + GRU + EO": 0.9873,
        "DDPG + GRU": 0.6278,
    }

    with open(INTERMEDIATE_FILE, "r", encoding="utf-8") as f:
        intermediate_data = json.load(f)

    for m_name, exp in expected_acc.items():
        assert m_name in intermediate_data, f"Missing {m_name} in intermediate results!"
        act = round(intermediate_data[m_name]["Accuracy"], 4)
        assert act == exp, f"Integrity violation for {m_name}: expected {exp}, got {act}"
        print(f"  [VERIFIED] {m_name:<20} Accuracy: {act:.4f} (Matches locked benchmark {exp})")

    # -------------------------------------------------------------
    # 4. Safe Append of Model 8 to Comparison & Intermediate
    # -------------------------------------------------------------
    print("\n[CHECK 4] Updating intermediate_results.json and final_model_comparison.csv...")
    intermediate_data["DDPG + GRU + EO"] = saved_results

    with open(INTERMEDIATE_FILE, "w", encoding="utf-8") as f:
        json.dump(intermediate_data, f, indent=2)
    print(f"  [SAVED] {INTERMEDIATE_FILE} updated with Model 8.")

    # Generate complete final_model_comparison.csv with all 8 models
    rows = []
    for m in MODEL_ORDER:
        if m in intermediate_data:
            e = intermediate_data[m]
            rows.append({
                "Model": m,
                "Accuracy": round(float(e["Accuracy"]), 4),
                "Precision": round(float(e["Precision"]), 4),
                "Recall": round(float(e["Recall"]), 4),
                "F1 Score": round(float(e["F1 Score"]), 4),
                "Specificity": round(float(e["Specificity"]), 4),
                "MCC": round(float(e["MCC"]), 4),
                "ROC-AUC": round(float(e["ROC-AUC"]), 4),
                "TN": int(e["TN"]),
                "FP": int(e["FP"]),
                "FN": int(e["FN"]),
                "TP": int(e["TP"]),
            })

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(COMPARISON_CSV, index=False)
    print(f"  [SAVED] {COMPARISON_CSV} updated with {len(rows)}/8 models.")

    print("\n" + "=" * 80)
    print("FINAL 8-MODEL BENCHMARK TABLE")
    print("=" * 80)
    print(df_comp.to_string(index=False))
    print("=" * 80)
    print("\n[ALL POST-TRAINING VERIFICATIONS PASSED SUCCESSFULLY]")


if __name__ == "__main__":
    main()

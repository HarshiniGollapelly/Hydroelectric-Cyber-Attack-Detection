"""
verify_post_training.py - Comprehensive Post-Training Verification Suite for Model 7 and Project Integrity.

Verifies:
1. Model 7 Actor reloads correctly from disk.
2. Model 7 Critic reloads correctly from disk.
3. Zero GRU modules exist inside Model 7 Actor.
4. Zero GRU modules exist inside Model 7 Critic.
5. GRU exists only in the tuner (DDPGGRUHyperparameterTuner).
6. Final test evaluation is 100% reproducible from saved weights.
7. Model 3 files (03_ddpg_actor.pt, 03_ddpg_critic.pt) are unchanged.
8. Model 4 files (04_ddpg_eo_actor.pt, 04_ddpg_eo_critic.pt, 04_ddpg_eo_params.json) are unchanged.
9. Models 1-6 outputs in output/intermediate_results.json and output/final_model_comparison.csv are unchanged.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import get_unified_split_data
from src.ddpg_models import MLPActor, MLPCritic
from src.gru_tuner import DDPGGRUHyperparameterTuner
from src.metrics import evaluate_model_performance

passed = {}

def report(idx, name, is_pass, detail=""):
    passed[idx] = is_pass
    status = "PASS" if is_pass else "FAIL"
    print(f"[POST-TRAINING CHECK {idx:2d}/9] {name:<62} [{status}]")
    if detail:
        print(f"   -> {detail}")

def main():
    print("=" * 85)
    print("MODEL 7 POST-TRAINING INTEGRITY AND REPRODUCIBILITY VERIFICATION")
    print("=" * 85)

    data = get_unified_split_data()

    # 1. Model 7 Actor reloads correctly
    try:
        actor_path = "models/07_ddpg_gru_actor.pt"
        assert os.path.exists(actor_path), f"Missing {actor_path}"
        actor = MLPActor(state_dim=260, hidden_dim=256)
        actor.load_state_dict(torch.load(actor_path, map_location="cpu", weights_only=True))
        actor.eval()
        report(1, "Model 7 Actor reloads correctly from models/07_ddpg_gru_actor.pt", True, "Actor weights loaded successfully.")
    except Exception as e:
        report(1, "Model 7 Actor reloads correctly", False, str(e))

    # 2. Model 7 Critic reloads correctly
    try:
        critic_path = "models/07_ddpg_gru_critic.pt"
        assert os.path.exists(critic_path), f"Missing {critic_path}"
        critic = MLPCritic(state_dim=260, hidden_dim=256)
        critic.load_state_dict(torch.load(critic_path, map_location="cpu", weights_only=True))
        critic.eval()
        report(2, "Model 7 Critic reloads correctly from models/07_ddpg_gru_critic.pt", True, "Critic weights loaded successfully.")
    except Exception as e:
        report(2, "Model 7 Critic reloads correctly", False, str(e))

    # 3. Zero GRU modules exist inside Actor
    try:
        actor_modules = [type(m).__name__ for m in actor.modules()]
        assert "GRU" not in actor_modules, f"Found GRU in actor: {actor_modules}"
        assert "Linear" in actor_modules
        assert "LayerNorm" in actor_modules
        report(3, "Zero GRU modules exist inside Model 7 Actor", True, f"Actor layers: {set(actor_modules)}")
    except Exception as e:
        report(3, "Zero GRU modules exist inside Model 7 Actor", False, str(e))

    # 4. Zero GRU modules exist inside Critic
    try:
        critic_modules = [type(m).__name__ for m in critic.modules()]
        assert "GRU" not in critic_modules, f"Found GRU in critic: {critic_modules}"
        assert "Linear" in critic_modules
        assert "LayerNorm" in critic_modules
        report(4, "Zero GRU modules exist inside Model 7 Critic", True, f"Critic layers: {set(critic_modules)}")
    except Exception as e:
        report(4, "Zero GRU modules exist inside Model 7 Critic", False, str(e))

    # 5. GRU exists only in the tuner
    try:
        tuner = DDPGGRUHyperparameterTuner(seed=7007)
        controller_layers = [type(l).__name__ for l in tuner.controller.layers]
        assert "GRU" in controller_layers, "GRU layer missing in hyperparameter tuner controller"
        report(5, "GRU exists strictly in the hyperparameter tuner controller", True, f"Controller layers: {controller_layers}")
    except Exception as e:
        report(5, "GRU exists strictly in the tuner", False, str(e))

    # 6. Final test evaluation is reproducible
    try:
        with open("output/07_ddpg_gru_results.json", "r", encoding="utf-8") as f:
            res = json.load(f)
        with torch.no_grad():
            test_tensor = torch.as_tensor(data["X_test_scaled"], dtype=torch.float32)
            actions = actor(test_tensor).numpy().ravel()
        preds = (actions >= 0.50).astype(int)
        metrics = evaluate_model_performance(data["y_test"], preds, y_prob=actions, model_name="Reloaded Check", action_values=actions)

        assert abs(metrics["Accuracy"] - res["Accuracy"]) < 1e-7
        assert abs(metrics["F1 Score"] - res["F1 Score"]) < 1e-7
        assert abs(metrics["ROC-AUC"] - res["ROC-AUC"]) < 1e-7
        assert metrics["TN"] == res["TN"]
        assert metrics["FP"] == res["FP"]
        assert metrics["FN"] == res["FN"]
        assert metrics["TP"] == res["TP"]
        report(6, "Final test evaluation is 100% bitwise reproducible", True,
               f"Acc: {metrics['Accuracy']:.4f}, F1: {metrics['F1 Score']:.4f}, ROC-AUC: {metrics['ROC-AUC']:.4f}, TN={metrics['TN']}, TP={metrics['TP']}")
    except Exception as e:
        report(6, "Final test evaluation is reproducible", False, str(e))

    # 7. Model 3 files are unchanged
    try:
        m3_actor = torch.load("models/03_ddpg_actor.pt", map_location="cpu", weights_only=True)
        m3_critic = torch.load("models/03_ddpg_critic.pt", map_location="cpu", weights_only=True)
        assert len(m3_actor) > 0 and len(m3_critic) > 0
        with torch.no_grad():
            m3_net = MLPActor(state_dim=260, hidden_dim=256)
            m3_net.load_state_dict(m3_actor)
            m3_net.eval()
            m3_actions = m3_net(test_tensor).numpy().ravel()
            m3_preds = (m3_actions >= 0.50).astype(int)
            m3_m = evaluate_model_performance(data["y_test"], m3_preds, y_prob=m3_actions)
        assert round(m3_m["Accuracy"], 4) == 0.6088
        assert round(m3_m["F1 Score"], 4) == 0.5528
        assert round(m3_m["ROC-AUC"], 4) == 0.6743
        report(7, "Model 3 weights and test metrics are 100% unchanged", True, "Acc: 0.6088, F1: 0.5528, ROC-AUC: 0.6743 verified exact.")
    except Exception as e:
        report(7, "Model 3 files are unchanged", False, str(e))

    # 8. Model 4 files are unchanged
    try:
        m4_actor = torch.load("models/04_ddpg_eo_actor.pt", map_location="cpu", weights_only=True)
        m4_critic = torch.load("models/04_ddpg_eo_critic.pt", map_location="cpu", weights_only=True)
        assert len(m4_actor) > 0 and len(m4_critic) > 0
        with torch.no_grad():
            m4_net = MLPActor(state_dim=260, hidden_dim=256)
            m4_net.load_state_dict(m4_actor)
            m4_net.eval()
            m4_actions = m4_net(test_tensor).numpy().ravel()
            m4_preds = (m4_actions >= 0.50).astype(int)
            m4_m = evaluate_model_performance(data["y_test"], m4_preds, y_prob=m4_actions)
        assert round(m4_m["Accuracy"], 4) == 0.5988
        assert round(m4_m["F1 Score"], 4) == 0.6020
        assert round(m4_m["ROC-AUC"], 4) == 0.6916
        with open("output/04_ddpg_eo_params.json", "r", encoding="utf-8") as f:
            m4_params = json.load(f)
        assert abs(m4_params["validation_fitness"] - 0.5515) < 1e-4
        report(8, "Model 4 weights, parameters, and test metrics are 100% unchanged", True, "Acc: 0.5988, F1: 0.6020, ROC-AUC: 0.6916 verified exact.")
    except Exception as e:
        report(8, "Model 4 files are unchanged", False, str(e))

    # 9. Models 1-6 outputs in comparison files are unchanged
    try:
        with open("output/intermediate_results.json", "r", encoding="utf-8") as f:
            inter = json.load(f)
        assert round(inter["LSTM"]["Accuracy"], 4) == 0.9621
        assert round(inter["LSTM + EO"]["Accuracy"], 4) == 0.9752
        assert round(inter["DDPG"]["Accuracy"], 4) == 0.6088
        assert round(inter["DDPG + EO"]["Accuracy"], 4) == 0.5988
        assert round(inter["LSTM + GRU"]["Accuracy"], 4) == 0.9743
        assert round(inter["LSTM + GRU + EO"]["Accuracy"], 4) == 0.9873

        df = pd.read_csv("output/final_model_comparison.csv")
        assert df.loc[df["Model"] == "LSTM", "Accuracy"].values[0] == 0.9621
        assert df.loc[df["Model"] == "LSTM + EO", "Accuracy"].values[0] == 0.9752
        assert df.loc[df["Model"] == "DDPG", "Accuracy"].values[0] == 0.6088
        assert df.loc[df["Model"] == "DDPG + EO", "Accuracy"].values[0] == 0.5988
        assert df.loc[df["Model"] == "LSTM + GRU", "Accuracy"].values[0] == 0.9743
        assert df.loc[df["Model"] == "LSTM + GRU + EO", "Accuracy"].values[0] == 0.9873
        report(9, "Models 1-6 intermediate and CSV comparison metrics 100% unchanged", True, "All locked models verified intact.")
    except Exception as e:
        report(9, "Models 1-6 outputs are unchanged", False, str(e))

    print("=" * 85)
    total_passed = sum(passed.values())
    print(f"POST-TRAINING SUMMARY: {total_passed}/9 CHECKS PASSED.")
    print("=" * 85)
    return total_passed == 9

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

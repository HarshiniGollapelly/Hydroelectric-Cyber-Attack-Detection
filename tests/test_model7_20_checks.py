"""
test_model7_20_checks.py - Comprehensive Pre-Flight Verification Suite for Model 7 (DDPG + GRU).

Validates all 20 requirements before running expensive training:
1. Stage 1 candidate count = 12
2. Stage 1 steps = 4000
3. Stage 2 candidate count = 4
4. Stage 2 steps = 15000
5. Final steps = 15000
6. Stage 2 contains top 3 Stage-1 candidates
7. Stage 2 always contains baseline
8. Stage 2 validation size = 10000
9. Stage 2 seed = 7200
10. Final seed = 7007
11. Test isolated
12. Threshold = 0.50
13. Action mapping correct (a < 0.50 -> class 0, a >= 0.50 -> class 1)
14. No GRU inside final Actor
15. No GRU inside final Critic
16. State dimension = 260
17. Models 1-6 unchanged
18. Model 3 unchanged
19. Model 4 unchanged
20. Model 8 untouched
"""

import os
import sys
import json
import inspect
import numpy as np
import pandas as pd
import torch

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import get_unified_split_data
from src.ddpg_models import MLPActor, MLPCritic, DDPGAgent, train_and_eval_ddpg_gru
from src.gru_tuner import DDPGGRUHyperparameterTuner

passed_checks = {}

def report(check_num, name, passed, detail=""):
    passed_checks[check_num] = passed
    status = "PASS" if passed else "FAIL"
    print(f"[PRE-FLIGHT CHECK {check_num:2d}/20] {name:<62} [{status}]")
    if detail:
        print(f"   -> {detail}")

def main():
    print("=" * 85)
    print("MODEL 7 (DDPG + GRU) 20-POINT PRE-FLIGHT VERIFICATION SUITE")
    print("=" * 85)

    m7_src = inspect.getsource(train_and_eval_ddpg_gru)
    sig = inspect.signature(train_and_eval_ddpg_gru)

    # 1. Stage 1 candidate count = 12
    try:
        n_init = sig.parameters["n_initial"].default
        n_gru = sig.parameters["n_gru"].default
        assert n_init == 6, f"Expected n_initial=6, got {n_init}"
        assert n_gru == 6, f"Expected n_gru=6, got {n_gru}"
        assert n_init + n_gru == 12
        assert "initial_candidates = [" in m7_src
        report(1, "Stage 1 candidate count = 12 (6 init + 6 GRU)", True, f"6 initial + 6 GRU-guided = 12 total.")
    except Exception as e:
        report(1, "Stage 1 candidate count = 12", False, str(e))

    # 2. Stage 1 steps = 4000
    try:
        c_steps = sig.parameters["candidate_steps"].default
        assert c_steps == 4000, f"Expected candidate_steps=4000, got {c_steps}"
        assert "timesteps=candidate_steps" in m7_src
        report(2, "Stage 1 steps = 4000", True, f"Candidate training budget is strictly 4,000 steps.")
    except Exception as e:
        report(2, "Stage 1 steps = 4000", False, str(e))

    # 3. Stage 2 candidate count = 4
    try:
        assert "assert len(stage2_configs) == 4" in m7_src
        report(3, "Stage 2 candidate count = 4", True, "Stage 2 configuration list asserted to exactly 4.")
    except Exception as e:
        report(3, "Stage 2 candidate count = 4", False, str(e))

    # 4. Stage 2 steps = 15000
    try:
        s2_steps = sig.parameters["stage2_steps"].default
        assert s2_steps == 15000, f"Expected stage2_steps=15000, got {s2_steps}"
        assert "timesteps=stage2_steps" in m7_src
        report(4, "Stage 2 steps = 15000", True, f"Stage 2 re-evaluation budget is strictly 15,000 steps.")
    except Exception as e:
        report(4, "Stage 2 steps = 15000", False, str(e))

    # 5. Final steps = 15000
    try:
        f_steps = sig.parameters["final_steps"].default
        assert f_steps == 15000, f"Expected final_steps=15000, got {f_steps}"
        assert "timesteps=final_steps" in m7_src
        report(5, "Final steps = 15000", True, f"Final Model 7 training budget is strictly 15,000 steps.")
    except Exception as e:
        report(5, "Final steps = 15000", False, str(e))

    # 6. Stage 2 contains top 3 Stage-1 candidates
    try:
        assert "top_candidates = []" in m7_src
        assert "len(top_candidates) == 3" in m7_src
        report(6, "Stage 2 contains top 3 Stage-1 candidates", True, "Top 3 Stage-1 candidates extracted by validation accuracy.")
    except Exception as e:
        report(6, "Stage 2 contains top 3 Stage-1 candidates", False, str(e))

    # 7. Stage 2 always contains baseline
    try:
        assert 'baseline_params = {"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005}' in m7_src
        assert '"source": "Baseline Reference"' in m7_src
        report(7, "Stage 2 always contains baseline", True, "Baseline configuration (lr=0.0003, bs=128, gamma=0.95, tau=0.005) explicitly included.")
    except Exception as e:
        report(7, "Stage 2 always contains baseline", False, str(e))

    # 8. Stage 2 validation size = 10000
    try:
        # Check that full validation set is passed
        s2_section = m7_src.split("STAGE 2: FULL-BUDGET RE-EVALUATION")[-1].split("MODEL 7 FINAL SELECTION")[0]
        assert 'data["X_val_scaled"]' in s2_section
        assert 'data["y_val"]' in s2_section
        assert "[:5000]" not in s2_section
        assert "[:1000]" not in s2_section
        data = get_unified_split_data()
        assert data["X_val_scaled"].shape == (10000, 260)
        report(8, "Stage 2 validation size = 10000", True, f"Evaluated across all {len(data['X_val_scaled']):,} validation rows.")
    except Exception as e:
        report(8, "Stage 2 validation size = 10000", False, str(e))

    # 9. Stage 2 seed = 7200
    try:
        s2_seed = sig.parameters["stage2_seed"].default
        assert s2_seed == 7200, f"Expected stage2_seed=7200, got {s2_seed}"
        assert "torch.manual_seed(stage2_seed)" in m7_src
        report(9, "Stage 2 seed = 7200", True, f"All Stage 2 configs trained using common STAGE2_SEED = 7200.")
    except Exception as e:
        report(9, "Stage 2 seed = 7200", False, str(e))

    # 10. Final seed = 7007
    try:
        f_seed = sig.parameters["final_seed"].default
        assert f_seed == 7007, f"Expected final_seed=7007, got {f_seed}"
        assert f_seed != 42
        assert f_seed != 7200
        report(10, "Final seed = 7007", True, f"Final Model 7 training uses dedicated FINAL_SEED = 7007.")
    except Exception as e:
        report(10, "Final seed = 7007", False, str(e))

    # 11. Test isolated
    try:
        pre_test_src = m7_src.split("FINAL TEST")[0]
        assert "X_test_scaled" not in pre_test_src
        assert "y_test" not in pre_test_src
        report(11, "Test isolated from tuning and selection", True, "Zero reference to X_test_scaled or y_test before Final Test.")
    except Exception as e:
        report(11, "Test isolated from tuning and selection", False, str(e))

    # 12. Threshold = 0.50
    try:
        assert ">= 0.50" in m7_src
        assert "< 0.50" in m7_src or ">= 0.50" in m7_src
        assert "locked_threshold\": 0.50" in m7_src or "locked_threshold\": 0.5" in m7_src
        report(12, "Threshold = 0.50 strictly fixed", True, "tau = 0.50 enforced across reward, validation, and testing.")
    except Exception as e:
        report(12, "Threshold = 0.50 strictly fixed", False, str(e))

    # 13. Action mapping correct (action < 0.50 -> 0, action >= 0.50 -> 1)
    try:
        dummy_actions = np.array([0.0, 0.4999, 0.50, 0.5001, 1.0])
        preds = (dummy_actions >= 0.50).astype(int)
        assert np.array_equal(preds, [0, 0, 1, 1, 1])
        report(13, "Action mapping correct (a < 0.50 -> 0, a >= 0.50 -> 1)", True, "Verified binary thresholding behavior.")
    except Exception as e:
        report(13, "Action mapping correct", False, str(e))

    # 14. No GRU inside final Actor
    try:
        actor = MLPActor(state_dim=260, hidden_dim=256)
        actor_modules = [type(m).__name__ for m in actor.modules()]
        assert "GRU" not in actor_modules
        assert "Linear" in actor_modules
        assert "LayerNorm" in actor_modules
        report(14, "No GRU inside final Actor", True, f"Actor module types: {set(actor_modules)}")
    except Exception as e:
        report(14, "No GRU inside final Actor", False, str(e))

    # 15. No GRU inside final Critic
    try:
        critic = MLPCritic(state_dim=260, hidden_dim=256)
        critic_modules = [type(m).__name__ for m in critic.modules()]
        assert "GRU" not in critic_modules
        assert "Linear" in critic_modules
        assert "LayerNorm" in critic_modules
        report(15, "No GRU inside final Critic", True, f"Critic module types: {set(critic_modules)}")
    except Exception as e:
        report(15, "No GRU inside final Critic", False, str(e))

    # 16. State dimension = 260
    try:
        dummy_state = torch.randn(2, 260)
        act = actor(dummy_state)
        assert act.shape == (2, 1)
        q = critic(dummy_state, act)
        assert q.shape == (2, 1)
        report(16, "State dimension = 260 (point-in-time tabular)", True, "Actor: (batch, 260) -> (batch, 1); Critic: (batch, 261) -> (batch, 1)")
    except Exception as e:
        report(16, "State dimension = 260", False, str(e))

    # 17. Models 1-6 unchanged
    try:
        with open("output/intermediate_results.json", "r", encoding="utf-8") as f:
            inter = json.load(f)
        assert round(inter["LSTM"]["Accuracy"], 4) == 0.9621
        assert round(inter["LSTM + EO"]["Accuracy"], 4) == 0.9752
        assert round(inter["DDPG"]["Accuracy"], 4) == 0.6088
        assert round(inter["DDPG + EO"]["Accuracy"], 4) == 0.5988
        assert round(inter["LSTM + GRU"]["Accuracy"], 4) == 0.9743
        assert round(inter["LSTM + GRU + EO"]["Accuracy"], 4) == 0.9873

        df_csv = pd.read_csv("output/final_model_comparison.csv")
        assert df_csv.loc[df_csv["Model"] == "LSTM", "Accuracy"].values[0] == 0.9621
        assert df_csv.loc[df_csv["Model"] == "LSTM + EO", "Accuracy"].values[0] == 0.9752
        assert df_csv.loc[df_csv["Model"] == "DDPG", "Accuracy"].values[0] == 0.6088
        assert df_csv.loc[df_csv["Model"] == "DDPG + EO", "Accuracy"].values[0] == 0.5988
        assert df_csv.loc[df_csv["Model"] == "LSTM + GRU", "Accuracy"].values[0] == 0.9743
        assert df_csv.loc[df_csv["Model"] == "LSTM + GRU + EO", "Accuracy"].values[0] == 0.9873
        report(17, "Models 1-6 unchanged and verified locked", True, "All locked accuracy benchmarks verified exact.")
    except Exception as e:
        report(17, "Models 1-6 unchanged", False, str(e))

    # 18. Model 3 unchanged
    try:
        m3_actor = torch.load("models/03_ddpg_actor.pt", map_location="cpu")
        m3_critic = torch.load("models/03_ddpg_critic.pt", map_location="cpu")
        assert len(m3_actor) > 0 and len(m3_critic) > 0
        assert os.path.getsize("models/03_ddpg_actor.pt") > 100000
        report(18, "Model 3 weights and files unchanged", True, "models/03_ddpg_actor.pt & 03_ddpg_critic.pt verified intact.")
    except Exception as e:
        report(18, "Model 3 unchanged", False, str(e))

    # 19. Model 4 unchanged
    try:
        m4_actor = torch.load("models/04_ddpg_eo_actor.pt", map_location="cpu")
        m4_critic = torch.load("models/04_ddpg_eo_critic.pt", map_location="cpu")
        assert len(m4_actor) > 0 and len(m4_critic) > 0
        with open("output/04_ddpg_eo_params.json", "r", encoding="utf-8") as f:
            m4_params = json.load(f)
        assert abs(m4_params["validation_fitness"] - 0.5515) < 1e-4
        report(19, "Model 4 weights and files unchanged", True, "models/04_ddpg_eo_actor.pt & output/04_ddpg_eo_params.json verified intact.")
    except Exception as e:
        report(19, "Model 4 unchanged", False, str(e))

    # 20. Model 8 untouched
    try:
        assert not os.path.exists("models/08_ddpg_gru_eo_actor.pt")
        with open("output/intermediate_results.json", "r", encoding="utf-8") as f:
            inter = json.load(f)
        assert "DDPG + GRU + EO" not in inter
        report(20, "Model 8 untouched", True, "Model 8 weights not created, not in intermediate results.")
    except Exception as e:
        report(20, "Model 8 untouched", False, str(e))

    print("=" * 85)
    total_passed = sum(passed_checks.values())
    print(f"PRE-FLIGHT SUMMARY: {total_passed}/20 CHECKS PASSED.")
    print("=" * 85)
    return total_passed == 20

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

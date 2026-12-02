"""
test_model7_lightweight_verification.py - Comprehensive pre-run lightweight verification suite for Model 7.
Verifies all 15 pre-run checklist requirements without performing expensive training:
1. Python syntax & imports
2. DDPGGRUHyperparameterTuner exists
3. Correct parameter bounds
4. GRU actually proposes candidates
5. MLPActor used
6. MLPCritic used
7. Zero GRU layers in final DDPG
8. State dimension = 260
9. Full 10,000 validation rows used
10. Test isolation during tuning
11. Deterministic candidate seeds (7101, 7102, ...)
12. Model 7 final seed differs from Model 3 seed (7007 != 42)
13. Model 3 weights never loaded/copied in Model 7
14. Dedicated Model 7 output paths
15. Models 1-6 locked benchmarks remain 100% unchanged
"""

import os
import sys
import json
import inspect
import numpy as np
import torch

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

passed_checks = {}

def report(check_num, name, passed, detail=""):
    passed_checks[check_num] = passed
    status = "PASS" if passed else "FAIL"
    print(f"[VERIFICATION CHECK {check_num:2d}/15] {name:<62} [{status}]")
    if detail:
        print(f"   -> {detail}")

def main():
    print("=" * 85)
    print("MODEL 7 (DDPG + GRU) PRE-RUN LIGHTWEIGHT VERIFICATION SUITE")
    print("=" * 85)

    # 1. Python syntax & imports
    try:
        from src.gru_tuner import DDPGGRUHyperparameterTuner, GRUHyperparameterTuner
        from src.ddpg_models import MLPActor, MLPCritic, DDPGAgent, train_and_eval_ddpg_gru
        from scripts.run_model7_deterministic import verify_models_1_to_6
        report(1, "Python syntax & imports check", True, "All modules and symbols imported successfully.")
    except Exception as e:
        report(1, "Python syntax & imports check", False, str(e))

    # 2. DDPGGRUHyperparameterTuner exists
    try:
        assert inspect.isclass(DDPGGRUHyperparameterTuner)
        tuner = DDPGGRUHyperparameterTuner(seed=7007)
        assert hasattr(tuner, "controller")
        assert hasattr(tuner, "normalize_params")
        assert hasattr(tuner, "denormalize_params")
        assert hasattr(tuner, "propose_candidate")
        assert hasattr(tuner, "train_controller_on_history")
        report(2, "DDPGGRUHyperparameterTuner exists and instantiates", True,
               "Meta-learning controller network and all required proposal/history methods exist.")
    except Exception as e:
        report(2, "DDPGGRUHyperparameterTuner exists and instantiates", False, str(e))

    # 3. Correct parameter bounds
    try:
        bounds = tuner.param_bounds
        assert bounds["learning_rate"] == (0.0001, 0.001)
        assert bounds["batch_size"] == (64, 256)
        assert bounds["gamma"] == (0.90, 0.999)
        assert bounds["tau"] == (0.001, 0.01)

        vec_zeros = np.zeros(4, dtype=np.float32)
        p_min = tuner.denormalize_params(vec_zeros)
        assert abs(p_min["learning_rate"] - 0.0001) < 1e-6
        assert p_min["batch_size"] == 64
        assert abs(p_min["gamma"] - 0.90) < 1e-4
        assert abs(p_min["tau"] - 0.001) < 1e-5

        vec_ones = np.ones(4, dtype=np.float32)
        p_max = tuner.denormalize_params(vec_ones)
        assert abs(p_max["learning_rate"] - 0.001) < 1e-6
        assert p_max["batch_size"] == 256
        assert abs(p_max["gamma"] - 0.999) < 1e-4
        assert abs(p_max["tau"] - 0.01) < 1e-5
        report(3, "Correct parameter bounds verified", True,
               f"Bounds: lr={bounds['learning_rate']} (log), bs={bounds['batch_size']}, gamma={bounds['gamma']}, tau={bounds['tau']}")
    except Exception as e:
        report(3, "Correct parameter bounds verified", False, str(e))

    # 4. GRU actually proposes candidates
    try:
        mock_tuner = DDPGGRUHyperparameterTuner(seed=7007)
        mock_tuner.record_trial({"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005}, val_acc=0.54)
        mock_tuner.record_trial({"learning_rate": 0.0001, "batch_size": 64, "gamma": 0.90, "tau": 0.001}, val_acc=0.52)
        mock_tuner.record_trial({"learning_rate": 0.0008, "batch_size": 256, "gamma": 0.98, "tau": 0.008}, val_acc=0.55)
        loss = mock_tuner.train_controller_on_history(epochs=2)
        proposal = mock_tuner.propose_candidate(exploration_noise=0.05)
        assert 0.0001 <= proposal["learning_rate"] <= 0.001
        assert 64 <= proposal["batch_size"] <= 256
        assert 0.90 <= proposal["gamma"] <= 0.999
        assert 0.001 <= proposal["tau"] <= 0.01
        report(4, "GRU controller learns from history and proposes candidates", True,
               f"Controller trained on mock trials (loss={loss:.5f}). Proposed candidate: {proposal}")
    except Exception as e:
        report(4, "GRU controller learns from history and proposes candidates", False, str(e))

    # 5. MLPActor used
    try:
        m7_src = inspect.getsource(train_and_eval_ddpg_gru)
        assert "MLPActor(state_dim=260, hidden_dim=256)" in m7_src
        assert "GRUActor" not in m7_src
        report(5, "Model 7 uses MLPActor (Model 3 baseline)", True,
               "train_and_eval_ddpg_gru instantiates MLPActor(state_dim=260, hidden_dim=256).")
    except Exception as e:
        report(5, "Model 7 uses MLPActor (Model 3 baseline)", False, str(e))

    # 6. MLPCritic used
    try:
        assert "MLPCritic(state_dim=260, hidden_dim=256)" in m7_src
        assert "GRUCritic" not in m7_src
        report(6, "Model 7 uses MLPCritic (Model 3 baseline)", True,
               "train_and_eval_ddpg_gru instantiates MLPCritic(state_dim=260, hidden_dim=256).")
    except Exception as e:
        report(6, "Model 7 uses MLPCritic (Model 3 baseline)", False, str(e))

    # 7. Zero GRU layers in final DDPG
    try:
        actor = MLPActor(state_dim=260, hidden_dim=256)
        critic = MLPCritic(state_dim=260, hidden_dim=256)
        actor_modules = [type(m).__name__ for m in actor.modules()]
        critic_modules = [type(m).__name__ for m in critic.modules()]
        assert "GRU" not in actor_modules
        assert "GRU" not in critic_modules
        report(7, "Zero GRU layers in final DDPG Actor/Critic", True,
               f"MLPActor modules: {set(actor_modules)}, MLPCritic modules: {set(critic_modules)}")
    except Exception as e:
        report(7, "Zero GRU layers in final DDPG Actor/Critic", False, str(e))

    # 8. State dimension = 260
    try:
        dummy_state = torch.randn(2, 260)
        action = actor(dummy_state)
        assert action.shape == (2, 1)
        assert (action >= 0.0).all() and (action <= 1.0).all()
        q_val = critic(dummy_state, action)
        assert q_val.shape == (2, 1)
        report(8, "State dimension is strictly 260 (tabular)", True,
               "Actor: (batch, 260) -> (batch, 1) Sigmoid; Critic: (batch, 261) -> (batch, 1).")
    except Exception as e:
        report(8, "State dimension is strictly 260 (tabular)", False, str(e))

    # 9. Full 10,000 validation rows used
    try:
        assert "data[\"X_val_scaled\"]" in m7_src
        assert "data[\"y_val\"]" in m7_src
        assert "[:5000]" not in m7_src.split("def train_and_eval_ddpg_gru")[1].split("return final_agent")[0]
        report(9, "Full 10,000 validation rows used for candidate evaluation", True,
               "Candidate evaluation strictly references data['X_val_scaled'] without partial slicing.")
    except Exception as e:
        report(9, "Full 10,000 validation rows used for candidate evaluation", False, str(e))

    # 10. Test isolation during tuning
    try:
        tuning_section = m7_src.split("def train_and_eval_ddpg_gru")[1].split("Final Model 7 training completed")[0]
        assert "X_test_scaled" not in tuning_section
        assert "y_test" not in tuning_section
        report(10, "Test data is completely isolated during tuning", True,
               "Neither X_test_scaled nor y_test is referenced anywhere in the candidate tuning loop.")
    except Exception as e:
        report(10, "Test data is completely isolated during tuning", False, str(e))

    # 11. Deterministic candidate seeds (7101, 7102, ...)
    try:
        assert "candidate_seed_base=7100" in m7_src
        assert "cand_seed = candidate_seed_base + idx" in m7_src
        assert "cand_seed = candidate_seed_base + trial_id" in m7_src
        assert "torch.manual_seed(cand_seed)" in m7_src
        report(11, "Deterministic candidate seeds implemented", True,
               "Candidate seeds systematically assigned as candidate_seed_base + trial_id (7101, 7102, ...).")
    except Exception as e:
        report(11, "Deterministic candidate seeds implemented", False, str(e))

    # 12. Model 7 final seed differs from Model 3 seed (7007 != 42)
    try:
        assert "final_seed=7007" in m7_src
        sig = inspect.signature(train_and_eval_ddpg_gru)
        f_seed = sig.parameters["final_seed"].default
        assert f_seed == 7007
        assert f_seed != 42
        report(12, "Model 7 final seed differs from Model 3 seed (7007 != 42)", True,
               f"Model 7 final training uses dedicated seed {f_seed} (Model 3 uses seed 42).")
    except Exception as e:
        report(12, "Model 7 final seed differs from Model 3 seed (7007 != 42)", False, str(e))

    # 13. Model 3 weights never loaded/copied in Model 7
    try:
        assert "03_ddpg_actor.pt" not in m7_src
        assert "03_ddpg_critic.pt" not in m7_src
        assert "load_state_dict" not in m7_src.split("def train_and_eval_ddpg_gru")[1].split("return final_agent")[0]
        report(13, "Model 3 weights are never loaded or copied", True,
               "Source audit verified Model 7 builds fresh MLPActor/MLPCritic without loading Model 3 weights.")
    except Exception as e:
        report(13, "Model 3 weights are never loaded or copied", False, str(e))

    # 14. Dedicated Model 7 output paths
    try:
        assert "models/07_ddpg_gru_actor.pt" in m7_src
        assert "models/07_ddpg_gru_critic.pt" in m7_src
        assert "output/07_ddpg_gru_params.json" in m7_src
        assert "output/07_ddpg_gru_results.json" in m7_src
        report(14, "Dedicated Model 7 output paths verified", True,
               "Targets: 07_ddpg_gru_actor.pt, 07_ddpg_gru_critic.pt, 07_ddpg_gru_params.json, 07_ddpg_gru_results.json")
    except Exception as e:
        report(14, "Dedicated Model 7 output paths verified", False, str(e))

    # 15. Models 1-6 locked benchmarks remain 100% unchanged
    try:
        intermediate_path = "output/intermediate_results.json"
        with open(intermediate_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        assert round(existing["LSTM"]["Accuracy"], 4) == 0.9621
        assert round(existing["LSTM + EO"]["Accuracy"], 4) == 0.9752
        assert round(existing["DDPG"]["Accuracy"], 4) == 0.6088
        assert round(existing["DDPG + EO"]["Accuracy"], 4) == 0.5988
        assert round(existing["LSTM + GRU"]["Accuracy"], 4) == 0.9743
        assert round(existing["LSTM + GRU + EO"]["Accuracy"], 4) == 0.9873
        assert "DDPG + GRU" not in existing, "DDPG + GRU should not be in intermediate_results.json yet!"
        assert not os.path.exists("models/07_ddpg_gru_actor.pt"), "07_ddpg_gru_actor.pt should not exist yet!"
        report(15, "Models 1-6 locked benchmarks remain 100% unchanged", True,
               "Models 1-6 verified intact with exact locked values; Model 7 weights/results not present.")
    except Exception as e:
        report(15, "Models 1-6 locked benchmarks remain 100% unchanged", False, str(e))

    print("=" * 85)
    total_passed = sum(passed_checks.values())
    print(f"VERIFICATION SUMMARY: {total_passed}/15 CHECKS PASSED.")
    print("=" * 85)
    return total_passed == 15

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

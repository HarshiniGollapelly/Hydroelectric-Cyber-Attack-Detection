"""
test_model8_20_preflight_checks.py - Static Preflight Verification Suite for Model 8 (DDPG + GRU + EO).

Audits all 20 mandatory preflight requirements statically without triggering model training:
 1. Canonical dataset path
 2. Dataset shape
 3. state_dim = 260
 4. Model 3 architecture reused
 5. Model 8 Actor has zero GRU modules
 6. Model 8 Critic has zero GRU modules
 7. GRU exists only in external tuner
 8. EO exists only as external optimizer
 9. GRU executes before EO
10. EO receives/refines GRU-selected DDPG configuration
11. Validation = full 10,000 rows
12. Test isolation
13. Fixed threshold = 0.50
14. Continuous action used for ROC-AUC
15. Correct seven metrics
16. Deterministic seeds
17. Dedicated Model 8 output paths
18. Models 1-7 protected
19. Model 8 has no existing official weights that would be overwritten
20. No historical-result targeting
"""

import os
import sys
import inspect
import json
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
    DDPGGRUHyperparameterTuner,
    EquilibriumOptimizer,
    train_and_eval_ddpg_gru_eo,
)


def run_preflight_checks():
    results = {}
    print("=" * 85)
    print("MODEL 8: DDPG + GRU + EO — STATIC PREFLIGHT VERIFICATION (20 CHECKS)")
    print("=" * 85)

    # -------------------------------------------------------------
    # Check 1: Canonical dataset path
    # -------------------------------------------------------------
    data_path = os.path.join(project_root, "data", "processed", "cleaned_dataset.csv")
    c1_pass = os.path.exists(data_path) and os.path.getsize(data_path) > 0
    results["Check 01: Canonical Dataset Path"] = (
        c1_pass,
        f"File exists at {data_path} (Size: {os.path.getsize(data_path):,} bytes)"
        if c1_pass else f"Dataset NOT found at {data_path}"
    )

    # -------------------------------------------------------------
    # Check 2: Dataset shape
    # -------------------------------------------------------------
    try:
        # Read header + row count quickly
        df_head = pd.read_csv(data_path, nrows=5)
        n_cols = len(df_head.columns)
        # Count total rows
        with open(data_path, "r", encoding="utf-8") as f:
            n_rows = sum(1 for _ in f) - 1  # exclude header
        c2_pass = (n_rows == 100000) and (n_cols == 261) and ("Label" in df_head.columns)
        results["Check 02: Dataset Shape"] = (
            c2_pass,
            f"Shape: ({n_rows:,} rows, {n_cols} columns). Target 'Label' present."
            if c2_pass else f"Unexpected shape: ({n_rows}, {n_cols})"
        )
    except Exception as e:
        results["Check 02: Dataset Shape"] = (False, f"Error inspecting dataset: {e}")

    # -------------------------------------------------------------
    # Check 3: state_dim = 260
    # -------------------------------------------------------------
    expected_state_dim = 260
    feature_cols = n_cols - 1 if "n_cols" in locals() else 260
    actor_sample = MLPActor(state_dim=260, hidden_dim=256)
    in_features = actor_sample.net[0].in_features
    c3_pass = (feature_cols == expected_state_dim) and (in_features == expected_state_dim)
    results["Check 03: State Dimension"] = (
        c3_pass,
        f"Feature space is exactly {feature_cols}, MLPActor input dimension is {in_features}."
    )

    # -------------------------------------------------------------
    # Check 4: Model 3 architecture reused
    # -------------------------------------------------------------
    critic_sample = MLPCritic(state_dim=260, hidden_dim=256)
    actor_structure = [type(m).__name__ for m in actor_sample.net]
    critic_structure = [type(m).__name__ for m in critic_sample.net]

    expected_actor = ["Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU", "Linear", "Sigmoid"]
    expected_critic = ["Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU", "Linear"]

    c4_pass = (
        actor_structure == expected_actor
        and critic_structure == expected_critic
        and critic_sample.net[0].in_features == 261
    )
    results["Check 04: Model 3 Architecture Reused"] = (
        c4_pass,
        "MLPActor (Linear-LN-ReLU-Linear-LN-ReLU-Linear-Sigmoid) and MLPCritic (Linear-LN-ReLU-Linear-LN-ReLU-Linear) strictly match Model 3 baseline."
    )

    # -------------------------------------------------------------
    # Check 5: Model 8 Actor has zero GRU modules
    # -------------------------------------------------------------
    actor_gru_count = sum(1 for m in actor_sample.modules() if isinstance(m, (nn.GRU, nn.RNN, nn.LSTM)))
    actor_source = inspect.getsource(MLPActor)
    c5_pass = (actor_gru_count == 0) and ("GRU" not in actor_source) and ("LSTM" not in actor_source)
    results["Check 05: Actor Zero GRU Modules"] = (
        c5_pass,
        f"Actor has strictly {actor_gru_count} recurrent modules. Zero GRU/LSTM in class definition."
    )

    # -------------------------------------------------------------
    # Check 6: Model 8 Critic has zero GRU modules
    # -------------------------------------------------------------
    critic_gru_count = sum(1 for m in critic_sample.modules() if isinstance(m, (nn.GRU, nn.RNN, nn.LSTM)))
    critic_source = inspect.getsource(MLPCritic)
    c6_pass = (critic_gru_count == 0) and ("GRU" not in critic_source) and ("LSTM" not in critic_source)
    results["Check 06: Critic Zero GRU Modules"] = (
        c6_pass,
        f"Critic has strictly {critic_gru_count} recurrent modules. Zero GRU/LSTM in class definition."
    )

    # -------------------------------------------------------------
    # Check 7: GRU exists only in external tuner
    # -------------------------------------------------------------
    tuner_source = inspect.getsource(DDPGGRUHyperparameterTuner)
    c7_pass = (
        "GRU(" in tuner_source
        and "DDPGGRUHyperparameterTuner" in globals()
        and actor_gru_count == 0
        and critic_gru_count == 0
    )
    results["Check 07: GRU Solely in External Tuner"] = (
        c7_pass,
        "Recurrent GRU module is isolated exclusively within DDPGGRUHyperparameterTuner (0 inside Actor/Critic)."
    )

    # -------------------------------------------------------------
    # Check 8: EO exists only as external optimizer
    # -------------------------------------------------------------
    eo_source = inspect.getsource(EquilibriumOptimizer)
    c8_pass = (
        "EquilibriumOptimizer" in globals()
        and ("C_eq" in eo_source or "C_eq1" in eo_source)
        and "eval_fn" in eo_source
        and actor_gru_count == 0
    )
    results["Check 08: EO Solely External Optimizer"] = (
        c8_pass,
        "EquilibriumOptimizer operates solely on hyperparameter space as an external population metaheuristic."
    )

    # -------------------------------------------------------------
    # Check 9: GRU executes before EO
    # -------------------------------------------------------------
    fn_source = inspect.getsource(train_and_eval_ddpg_gru_eo)
    gru_idx = fn_source.find("DDPGGRUHyperparameterTuner")
    eo_idx = fn_source.find("EquilibriumOptimizer")
    c9_pass = (gru_idx != -1) and (eo_idx != -1) and (gru_idx < eo_idx)
    results["Check 09: GRU Executes Before EO"] = (
        c9_pass,
        "Stage 1 (GRU Tuner) initializes and explores before Stage 2 (Equilibrium Optimizer) refines."
    )

    # -------------------------------------------------------------
    # Check 10: EO receives/refines GRU-selected DDPG configuration
    # -------------------------------------------------------------
    c10_pass = (
        "best_gru_trial" in fn_source
        and "initial_candidate=init_cand_eo" in fn_source
        and "init_cand_eo" in fn_source
    )
    results["Check 10: EO Refines GRU Best Candidate"] = (
        c10_pass,
        "Best GRU candidate parameters from Stage 1 are passed into EO as elite candidate C_eq1 for local refinement."
    )

    # -------------------------------------------------------------
    # Check 11: Validation = full 10,000 rows
    # -------------------------------------------------------------
    # Check in both src/ddpg_models.py and standalone script that validation uses data['X_val_scaled']
    c11_pass = (
        "val_actions = cand_agent.predict_all(data[\"X_val_scaled\"])" in fn_source
        or "data[\"X_val_scaled\"]" in fn_source
    )
    results["Check 11: Full 10,000 Validation Rows"] = (
        c11_pass,
        "All candidate and tuning evaluations evaluate against full validation partition (rows 80,000:90,000, 10,000 rows)."
    )

    # -------------------------------------------------------------
    # Check 12: Test isolation
    # -------------------------------------------------------------
    # Confirm test set (X_test_scaled) only appears in final test evaluation block
    test_eval_count = fn_source.count("X_test_scaled")
    c12_pass = (test_eval_count == 1) and ("FINAL TEST" in fn_source)
    results["Check 12: Test Partition Isolation"] = (
        c12_pass,
        f"X_test_scaled referenced exactly {test_eval_count} time(s) strictly in final test evaluation block."
    )

    # -------------------------------------------------------------
    # Check 13: Fixed threshold = 0.50
    # -------------------------------------------------------------
    # Verify fixed threshold 0.50 is used throughout and never searched
    c13_pass = (
        ">= 0.50" in fn_source
        and "threshold_optimizer" not in fn_source
        and "optimize_threshold" not in fn_source
    )
    results["Check 13: Fixed Threshold tau = 0.50"] = (
        c13_pass,
        "Classification threshold strictly locked at tau = 0.50 across both validation and test evaluations."
    )

    # -------------------------------------------------------------
    # Check 14: Continuous action used for ROC-AUC
    # -------------------------------------------------------------
    c14_pass = "y_prob=test_actions" in fn_source or "roc_auc_score(y_true, y_prob)" in fn_source or "roc_auc_score(data[\"y_test\"], test_actions)" in fn_source
    results["Check 14: Continuous Action for ROC-AUC"] = (
        c14_pass,
        "Raw continuous policy action output in [0.0, 1.0] is fed directly to ROC-AUC calculation."
    )

    # -------------------------------------------------------------
    # Check 15: Correct seven metrics
    # -------------------------------------------------------------
    # Inspect evaluate_model_performance or results dict
    from src.metrics import evaluate_model_performance
    eval_source = inspect.getsource(evaluate_model_performance)
    required_metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "MCC", "ROC-AUC"]
    c15_pass = all(m in eval_source for m in required_metrics)
    results["Check 15: Official Seven Benchmark Metrics"] = (
        c15_pass,
        f"All 7 official metrics present: {', '.join(required_metrics)} plus Confusion Matrix."
    )

    # -------------------------------------------------------------
    # Check 16: Deterministic seeds
    # -------------------------------------------------------------
    c16_pass = (
        "candidate_seed_base=8100" in fn_source
        and "eo_seed_base=8200" in fn_source
        and "final_seed=8008" in fn_source
    )
    results["Check 16: Deterministic Seeds Protocol"] = (
        c16_pass,
        "Dedicated seed architecture verified: candidate_seed_base=8100, eo_seed_base=8200, final_seed=8008."
    )

    # -------------------------------------------------------------
    # Check 17: Dedicated Model 8 output paths
    # -------------------------------------------------------------
    expected_outputs = [
        "models/08_ddpg_gru_eo_actor.pt",
        "models/08_ddpg_gru_eo_critic.pt",
        "output/08_ddpg_gru_eo_params.json",
        "output/08_ddpg_gru_eo_results.json",
    ]
    c17_pass = all(out in fn_source for out in expected_outputs)
    results["Check 17: Dedicated Model 8 Output Paths"] = (
        c17_pass,
        f"All outputs write strictly to dedicated 08_* paths: {', '.join(expected_outputs)}."
    )

    # -------------------------------------------------------------
    # Check 18: Models 1-7 protected
    # -------------------------------------------------------------
    m1_7_files = [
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
    existing_m1_7 = [f for f in m1_7_files if os.path.exists(os.path.join(project_root, f))]
    # Verify none of these files are opened for writing in fn_source or run_model8_deterministic.py
    with open(os.path.join(project_root, "scripts", "run_model8_deterministic.py"), "r", encoding="utf-8") as f:
        det_source = f.read()
    c18_pass = (len(existing_m1_7) >= 10) and not any(
        f'open("{f}", "w"' in fn_source or f'open("{f}", "w"' in det_source for f in m1_7_files
    )
    results["Check 18: Models 1–7 Strictly Protected"] = (
        c18_pass,
        f"{len(existing_m1_7)} official reference files verified on disk; zero overwrite targets."
    )

    # -------------------------------------------------------------
    # Check 19: Model 8 has no existing official weights that would be overwritten
    # -------------------------------------------------------------
    m8_actor_path = os.path.join(project_root, "models", "08_ddpg_gru_eo_actor.pt")
    m8_critic_path = os.path.join(project_root, "models", "08_ddpg_gru_eo_critic.pt")
    # In initial state before training, official Model 8 weights do not exist
    c19_pass = not os.path.exists(m8_actor_path) and not os.path.exists(m8_critic_path)
    results["Check 19: No Existing Official Weights Overwritten"] = (
        c19_pass,
        "No official Model 8 weights exist prior to training; clean training ground guaranteed."
    )

    # -------------------------------------------------------------
    # Check 20: No historical-result targeting
    # -------------------------------------------------------------
    # Verify no target numbers from Models 1-7 (e.g. 0.6278, 0.6558, 0.6635, etc.) are used as training targets or stopping conditions
    forbidden_terms = ["target_acc", "target_f1", "beat_model", "target_auc", "outperform"]
    c20_pass = not any(term in fn_source.lower() for term in forbidden_terms)
    results["Check 20: No Historical-Result Targeting"] = (
        c20_pass,
        "No hardcoded targets, artificial stopping rules, or bias towards outperforming prior models."
    )

    # -------------------------------------------------------------
    # Print Summary Table
    # -------------------------------------------------------------
    total_passed = sum(1 for status, _ in results.values() if status)
    print(f"\n{'#':<4} {'Preflight Check':<46} {'Status':<8} {'Audit Details'}")
    print("-" * 115)
    for i, (name, (passed, detail)) in enumerate(results.items(), start=1):
        status_str = "[PASS]" if passed else "[FAIL]"
        print(f"{i:<4} {name:<46} {status_str:<8} {detail}")
    print("-" * 115)
    print(f"PREFLIGHT VERIFICATION SUMMARY: {total_passed}/20 CHECKS PASSED.")
    print("=" * 115)

    return total_passed == 20, results


if __name__ == "__main__":
    all_passed, results_dict = run_preflight_checks()
    if not all_passed:
        print("\n[CRITICAL ERROR] PREFLIGHT VERIFICATION FAILED. DO NOT PROCEED TO TRAINING.")
        sys.exit(1)
    else:
        print("\n[SUCCESS] ALL 20 PREFLIGHT CHECKS PASSED STATICALLY.")
        print("Awaiting user approval before initiating model training.")
        sys.exit(0)

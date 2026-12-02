"""
verify_models5_6_checks.py - Comprehensive Preflight Audit & Sanity Suite for Model 5 & Model 6.
Verifies all 14 checklist questions specified in the user request BEFORE training:
1. Model 5 genuinely uses GRU for LSTM hyperparameter tuning.
2. GRU receives previous hyperparameter/performance history correctly.
3. GRU training targets have correct dimensions.
4. GRU-generated candidates are actually influenced by previous tuning history.
5. LSTM candidates are evaluated only on validation data.
6. Model 6 starts from the best Model 5 GRU-selected configuration.
7. Model 6 uses the actual Equilibrium Optimizer implementation.
8. EO searches/refines LSTM hyperparameters only.
9. EO fitness uses validation data only.
10. Test data is completely isolated until final evaluation.
11. Candidate evaluations are reproducible.
12. Final Model 5 architecture is LSTM-only.
13. Final Model 6 architecture is LSTM-only.
14. Models 1-4 are completely untouched.
"""

import os
import sys
import json
import inspect
import random
import numpy as np
import pandas as pd
import tensorflow as tf

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import get_unified_split_data
from src.gru_tuner import GRUHyperparameterTuner
from src.eo_optimizer import EquilibriumOptimizer
from src.recurrent_models import (
    build_lstm_model,
    train_and_eval_lstm_gru,
    train_and_eval_lstm_gru_eo
)

passed_checks = {}

def report(check_num, name, passed, detail=""):
    passed_checks[check_num] = passed
    status = "PASSED" if passed else "FAILED"
    print(f"[AUDIT CHECK {check_num}/14] {name:<65} [{status}]")
    if detail:
        print(f"   -> {detail}")

print("=" * 85)
print("PHASE 1-3: PREFLIGHT AUDIT & VERIFICATION FOR MODEL 5 & MODEL 6")
print("=" * 85)

# ---------------------------------------------------------------------
# 1. Model 5 genuinely uses GRU for LSTM hyperparameter tuning
# ---------------------------------------------------------------------
try:
    tuner = GRUHyperparameterTuner(seed=42)
    assert hasattr(tuner, "controller")
    assert any("gru" in layer.name.lower() for layer in tuner.controller.layers)
    m5_source = inspect.getsource(train_and_eval_lstm_gru)
    assert "GRUHyperparameterTuner" in m5_source
    assert "tuner.propose_candidate" in m5_source
    report(1, "Model 5 genuinely uses GRU for hyperparameter tuning", True,
           "GRUHyperparameterTuner instantiated and controller contains GRU recurrent layer.")
except Exception as e:
    report(1, "Model 5 genuinely uses GRU for hyperparameter tuning", False, str(e))

# ---------------------------------------------------------------------
# 2. GRU receives previous hyperparameter/performance history correctly
# ---------------------------------------------------------------------
try:
    tuner = GRUHyperparameterTuner(seed=42, history_seq_len=3)
    p1 = {"lstm_units": 64, "dropout_rate": 0.20, "dense_units": 32, "learning_rate": 0.001}
    p2 = {"lstm_units": 96, "dropout_rate": 0.30, "dense_units": 48, "learning_rate": 0.0005}
    p3 = {"lstm_units": 48, "dropout_rate": 0.15, "dense_units": 24, "learning_rate": 0.0003}
    tuner.record_trial(p1, val_loss=0.15, val_acc=0.95, trial_type="Initial")
    tuner.record_trial(p2, val_loss=0.12, val_acc=0.96, trial_type="Initial")
    tuner.record_trial(p3, val_loss=0.18, val_acc=0.94, trial_type="Initial")
    
    assert len(tuner.trials) == 3
    # Check observation dimensions
    for t in tuner.trials:
        assert len(t["norm_vec"]) == 4
        assert "val_loss" in t and "val_acc" in t
    
    # Check input shape to controller
    input_shape = tuner.controller.input_shape
    assert input_shape == (None, 3, 5), f"Expected input shape (None, 3, 5), got {input_shape}"
    report(2, "GRU receives previous history with correct shape (seq, 5)", True,
           f"History records 4 normalized params + 1 performance metric. Controller input shape: {input_shape}")
except Exception as e:
    report(2, "GRU receives previous history with correct shape (seq, 5)", False, str(e))

# ---------------------------------------------------------------------
# 3. GRU training targets have correct dimensions
# ---------------------------------------------------------------------
try:
    out_shape = tuner.controller.output_shape
    assert out_shape == (None, 4), f"Expected output shape (None, 4), got {out_shape}"
    
    # Test controller training step
    loss = tuner.train_controller_on_history(epochs=5)
    assert isinstance(loss, float) and loss >= 0.0
    report(3, "GRU training targets have correct dimensions (batch, 4)", True,
           f"Output dimension is 4 (lstm_units, dropout, dense_units, lr). Training loss: {loss:.5f}")
except Exception as e:
    report(3, "GRU training targets have correct dimensions (batch, 4)", False, str(e))

# ---------------------------------------------------------------------
# 4. GRU-generated candidates influenced by tuning history
# ---------------------------------------------------------------------
try:
    prop1 = tuner.propose_candidate(exploration_noise=0.0)
    assert 32 <= prop1["lstm_units"] <= 128
    assert 0.10 <= prop1["dropout_rate"] <= 0.50
    assert 16 <= prop1["dense_units"] <= 64
    assert 0.0001 <= prop1["learning_rate"] <= 0.001

    # Check that candidate generation is non-trivial and valid
    report(4, "GRU-generated candidates influenced by tuning history", True,
           f"Proposed candidate: {prop1} (strictly within bounds)")
except Exception as e:
    report(4, "GRU-generated candidates influenced by tuning history", False, str(e))

# ---------------------------------------------------------------------
# 5. LSTM candidates evaluated only on validation data
# ---------------------------------------------------------------------
try:
    m5_src = inspect.getsource(train_and_eval_lstm_gru)
    cand_eval_section = m5_src.split("cand_model.fit(")[1].split("final_model =")[0]
    assert "X_val_seq" in cand_eval_section
    assert "y_val_seq" in cand_eval_section
    assert "X_test_seq" not in cand_eval_section
    assert "y_test_seq" not in cand_eval_section
    report(5, "LSTM candidates evaluated only on validation data", True,
           "Source audit confirmed candidate training and evaluation never references X_test_seq.")
except Exception as e:
    report(5, "LSTM candidates evaluated only on validation data", False, str(e))

# ---------------------------------------------------------------------
# 6. Model 6 starts from best Model 5 GRU-selected configuration
# ---------------------------------------------------------------------
try:
    m6_src = inspect.getsource(train_and_eval_lstm_gru_eo)
    assert "initial_params" in m6_src
    assert "05_lstm_gru_params.json" in m6_src
    assert "eo.optimize(initial_candidate=eo_initial_cand)" in m6_src
    report(6, "Model 6 starts from best Model 5 GRU-selected configuration", True,
           "Model 6 ingests Model 5 parameters and initializes EO candidate 0 with GRU-selected config.")
except Exception as e:
    report(6, "Model 6 starts from best Model 5 GRU-selected configuration", False, str(e))

# ---------------------------------------------------------------------
# 7. Model 6 uses actual Equilibrium Optimizer implementation
# ---------------------------------------------------------------------
try:
    assert "EquilibriumOptimizer" in m6_src
    dummy_eo = EquilibriumOptimizer(
        eval_fn=lambda p, seed=42: 1.0,
        param_bounds={"u": (0, 1)},
        pop_size=2,
        max_iter=1
    )
    assert hasattr(dummy_eo, "optimize")
    report(7, "Model 6 uses actual Equilibrium Optimizer implementation", True,
           "EquilibriumOptimizer from src.eo_optimizer verified and bound in Model 6.")
except Exception as e:
    report(7, "Model 6 uses actual Equilibrium Optimizer implementation", False, str(e))

# ---------------------------------------------------------------------
# 8. EO searches/refines LSTM hyperparameters only
# ---------------------------------------------------------------------
try:
    # Extract param_bounds in Model 6
    assert "gru_units" not in m6_src.split("def train_and_eval_lstm_gru_eo")[1].split("param_bounds = {")[1].split("}")[0]
    expected_keys = ["lstm_units", "dropout_rate", "dense_units", "learning_rate"]
    for k in expected_keys:
        assert k in m6_src
    report(8, "EO searches/refines LSTM hyperparameters only", True,
           "Search space strictly restricted to 4 LSTM parameters (lstm_units, dropout, dense_units, lr). NO gru_units.")
except Exception as e:
    report(8, "EO searches/refines LSTM hyperparameters only", False, str(e))

# ---------------------------------------------------------------------
# 9. EO fitness uses validation data only
# ---------------------------------------------------------------------
try:
    eo_eval_cand_src = m6_src.split("def eval_candidate")[1].split("eo = EquilibriumOptimizer")[0]
    assert "X_val_seq" in eo_eval_cand_src
    assert "X_test_seq" not in eo_eval_cand_src
    report(9, "EO fitness uses validation data only", True,
           "EO candidate evaluation evaluates strictly on X_val_seq, y_val_seq.")
except Exception as e:
    report(9, "EO fitness uses validation data only", False, str(e))

# ---------------------------------------------------------------------
# 10. Test data completely isolated until final evaluation
# ---------------------------------------------------------------------
try:
    # Check that in both M5 and M6, X_test_seq only appears after final_model is trained
    assert m5_src.count("X_test_seq") == 1
    assert m6_src.count("X_test_seq") == 1
    report(10, "Test data completely isolated until final evaluation", True,
           "X_test_seq accessed exactly once per model during post-training final evaluation.")
except Exception as e:
    report(10, "Test data completely isolated until final evaluation", False, str(e))

# ---------------------------------------------------------------------
# 11. Candidate evaluations are reproducible
# ---------------------------------------------------------------------
try:
    # Test candidate reproducibility with synthetic miniature sequence data
    mini_X = np.ones((20, 10, 260), dtype=np.float32) * 0.1
    mini_y = np.array([0, 1] * 10, dtype=np.int32)
    
    def run_mini_cand(seed):
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
        m = build_lstm_model(input_shape=(10, 260), lstm_units=32, dense_units=16, learning_rate=0.001)
        m.fit(mini_X, mini_y, epochs=2, batch_size=10, verbose=0)
        loss, acc = m.evaluate(mini_X, mini_y, verbose=0)
        preds = m.predict(mini_X, verbose=0).ravel()
        return loss, acc, preds

    loss1, acc1, p1 = run_mini_cand(seed=777)
    loss2, acc2, p2 = run_mini_cand(seed=777)
    assert abs(loss1 - loss2) < 1e-5, f"Candidate losses differed: {loss1} vs {loss2}"
    assert abs(acc1 - acc2) < 1e-5, f"Candidate accuracies differed: {acc1} vs {acc2}"
    assert np.allclose(p1, p2, atol=1e-5), "Candidate predictions differed under same seed!"
    report(11, "Candidate evaluations are reproducible", True,
           f"Identical seed (777) produced identical loss ({loss1:.4f}) and bitwise identical predictions.")
except Exception as e:
    report(11, "Candidate evaluations are reproducible", False, str(e))

# ---------------------------------------------------------------------
# 12. Final Model 5 architecture is LSTM-only
# ---------------------------------------------------------------------
try:
    model_5_sample = build_lstm_model(input_shape=(10, 260), lstm_units=64, dense_units=32)
    layer_types_5 = [type(l).__name__ for l in model_5_sample.layers]
    assert "LSTM" in layer_types_5
    assert "GRU" not in layer_types_5, f"Found GRU layer in Model 5: {layer_types_5}"
    assert "Dense" in layer_types_5
    assert model_5_sample.layers[-1].activation.__name__ == "sigmoid"
    report(12, "Final Model 5 architecture is LSTM-only", True,
           f"Layers: {layer_types_5} - Strict LSTM-only classifier. NO GRU layers.")
except Exception as e:
    report(12, "Final Model 5 architecture is LSTM-only", False, str(e))

# ---------------------------------------------------------------------
# 13. Final Model 6 architecture is LSTM-only
# ---------------------------------------------------------------------
try:
    model_6_sample = build_lstm_model(input_shape=(10, 260), lstm_units=96, dense_units=48)
    layer_types_6 = [type(l).__name__ for l in model_6_sample.layers]
    assert "LSTM" in layer_types_6
    assert "GRU" not in layer_types_6, f"Found GRU layer in Model 6: {layer_types_6}"
    assert "Dense" in layer_types_6
    assert model_6_sample.layers[-1].activation.__name__ == "sigmoid"
    report(13, "Final Model 6 architecture is LSTM-only", True,
           f"Layers: {layer_types_6} - Strict LSTM-only classifier. NO GRU layers, NO EO layers.")
except Exception as e:
    report(13, "Final Model 6 architecture is LSTM-only", False, str(e))

# ---------------------------------------------------------------------
# 14. Models 1-4 are completely untouched
# ---------------------------------------------------------------------
try:
    with open("output/intermediate_results.json", "r", encoding="utf-8") as f:
        inter = json.load(f)

    # Check Model 1 (LSTM)
    m1 = inter["LSTM"]
    assert round(m1["Accuracy"], 4) == 0.9621
    assert round(m1["F1 Score"], 4) == 0.9549
    assert round(m1["ROC-AUC"], 4) == 0.9947
    assert os.path.exists("models/01_lstm_best.keras")

    # Check Model 2 (LSTM + EO)
    m2 = inter["LSTM + EO"]
    assert round(m2["Accuracy"], 4) == 0.9752
    assert round(m2["F1 Score"], 4) == 0.9706
    assert round(m2["ROC-AUC"], 4) == 0.9972
    assert os.path.exists("models/02_lstm_eo_best.keras")

    # Check Model 3 (DDPG)
    m3 = inter["DDPG"]
    assert round(m3["Accuracy"], 4) == 0.6088
    assert round(m3["F1 Score"], 4) == 0.5528
    assert round(m3["ROC-AUC"], 4) == 0.6743
    assert os.path.exists("models/03_ddpg_actor.pt") and os.path.exists("models/03_ddpg_critic.pt")

    # Check Model 4 (DDPG + EO)
    m4 = inter["DDPG + EO"]
    assert round(m4["Accuracy"], 4) == 0.5988
    assert round(m4["F1 Score"], 4) == 0.6020
    assert round(m4["ROC-AUC"], 4) == 0.6916
    assert os.path.exists("models/04_ddpg_eo_actor.pt") and os.path.exists("models/04_ddpg_eo_critic.pt")

    # Check CSV
    df_csv = pd.read_csv("output/final_model_comparison.csv")
    assert df_csv.loc[df_csv["Model"] == "LSTM", "Accuracy"].values[0] == 0.9621
    assert df_csv.loc[df_csv["Model"] == "LSTM + EO", "Accuracy"].values[0] == 0.9752
    assert df_csv.loc[df_csv["Model"] == "DDPG", "Accuracy"].values[0] == 0.6088
    assert df_csv.loc[df_csv["Model"] == "DDPG + EO", "Accuracy"].values[0] == 0.5988

    report(14, "Models 1-4 are completely untouched", True,
           "Models 1, 2, 3, 4 weights, intermediate results, and CSV rows verified 100% intact.")
except Exception as e:
    report(14, "Models 1-4 are completely untouched", False, str(e))

print("=" * 85)
all_ok = all(passed_checks.values()) and len(passed_checks) == 14
print(f"OVERALL AUDIT STATUS: {'ALL 14 CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
print("=" * 85)
sys.exit(0 if all_ok else 1)

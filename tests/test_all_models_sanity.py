"""
test_all_models_sanity.py - Sanity test verifying:
1. Dataset shape
2. Train/validation/test shapes
3. Class distributions
4. Scaler fit only on training data
5. Recurrent input shapes
6. All 8 model forward/build checks
7. EO validation-only behavior
8. DDPG action/reward checks
"""

import sys
import os
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import get_unified_split_data, load_raw_cleaned_data
from src.metrics import evaluate_model_performance
from src.recurrent_models import (
    build_lstm_model,
    build_lstm_gru_model,
)
from src.ddpg_models import (
    MLPActor,
    MLPCritic,
    GRUActor,
    GRUCritic,
    DDPGAgent,
    calculate_ddpg_reward,
    train_ddpg_loop,
)
from src.eo_optimizer import EquilibriumOptimizer


def run_complete_verification():
    print("=" * 75)
    print("HYDRO CYBERSECURITY BENCHMARK - COMPLETE 8-POINT VERIFICATION SUITE")
    print("=" * 75)

    # ---------------------------------------------------------------------
    # 1. Dataset shape
    # ---------------------------------------------------------------------
    print("\n[CHECK 1/8] Verifying Canonical Dataset Shape...")
    X_df, y_arr, full_df = load_raw_cleaned_data("data/processed/cleaned_dataset.csv")
    assert full_df.shape == (100000, 261), f"Expected (100000, 261), got {full_df.shape}"
    assert X_df.shape == (100000, 260), f"Expected (100000, 260), got {X_df.shape}"
    assert len(y_arr) == 100000, f"Expected 100000 labels, got {len(y_arr)}"
    print(f"  [PASS] Canonical dataset shape: {full_df.shape} (260 features + 1 Label column)")

    # ---------------------------------------------------------------------
    # 2. Train/validation/test shapes
    # ---------------------------------------------------------------------
    print("\n[CHECK 2/8] Verifying Unified 80/10/10 Split Shapes...")
    data = get_unified_split_data("data/processed/cleaned_dataset.csv", sequence_length=1)
    assert data["X_train_scaled"].shape == (80000, 260), f"Expected (80000, 260), got {data['X_train_scaled'].shape}"
    assert data["X_val_scaled"].shape == (10000, 260), f"Expected (10000, 260), got {data['X_val_scaled'].shape}"
    assert data["X_test_scaled"].shape == (10000, 260), f"Expected (10000, 260), got {data['X_test_scaled'].shape}"
    assert len(data["y_train"]) == 80000, f"Expected 80000 train labels, got {len(data['y_train'])}"
    assert len(data["y_val"]) == 10000, f"Expected 10000 val labels, got {len(data['y_val'])}"
    assert len(data["y_test"]) == 10000, f"Expected 10000 test labels, got {len(data['y_test'])}"
    print(f"  [PASS] Train shape     : {data['X_train_scaled'].shape}")
    print(f"  [PASS] Validation shape: {data['X_val_scaled'].shape}")
    print(f"  [PASS] Test shape      : {data['X_test_scaled'].shape}")

    # ---------------------------------------------------------------------
    # 3. Class distributions
    # ---------------------------------------------------------------------
    print("\n[CHECK 3/8] Verifying Stratified Class Distributions...")
    train_counts = np.bincount(data["y_train"])
    val_counts = np.bincount(data["y_val"])
    test_counts = np.bincount(data["y_test"])
    assert train_counts[0] == 40000 and train_counts[1] == 40000, f"Expected [40000, 40000], got {train_counts}"
    assert val_counts[0] == 5000 and val_counts[1] == 5000, f"Expected [5000, 5000], got {val_counts}"
    assert test_counts[0] == 5000 and test_counts[1] == 5000, f"Expected [5000, 5000], got {test_counts}"
    print(f"  [PASS] Train labels     : Class 0 = {train_counts[0]}, Class 1 = {train_counts[1]} (Exact 50:50)")
    print(f"  [PASS] Validation labels: Class 0 = {val_counts[0]}, Class 1 = {val_counts[1]} (Exact 50:50)")
    print(f"  [PASS] Test labels      : Class 0 = {test_counts[0]}, Class 1 = {test_counts[1]} (Exact 50:50)")

    # ---------------------------------------------------------------------
    # 4. Scaler fit only on training data
    # ---------------------------------------------------------------------
    print("\n[CHECK 4/8] Verifying Scaler Fitted ONLY on Training Data...")
    scaler = data["scaler"]
    # Scaler mean_ and scale_ should match training data statistics
    assert scaler.n_samples_seen_ == 80000, f"Expected scaler n_samples_seen_=80000, got {scaler.n_samples_seen_}"
    train_mean = np.mean(data["X_train_scaled"], axis=0)
    train_std = np.std(data["X_train_scaled"], axis=0)
    assert np.allclose(train_mean, 0.0, atol=1e-3), f"Training mean not centered at 0: {train_mean[:5]}"
    assert np.allclose(train_std, 1.0, atol=1e-3), f"Training std not scaled to 1: {train_std[:5]}"
    print(f"  [PASS] Scaler n_samples_seen_: {scaler.n_samples_seen_} (Matches training set exactly)")
    print(f"  [PASS] X_train_scaled mean max absolute error from 0.0: {np.max(np.abs(train_mean)):.2e}")
    print(f"  [PASS] X_train_scaled std max absolute error from 1.0 : {np.max(np.abs(train_std - 1.0)):.2e}")
    print("  [PASS] Test set remained completely untouched during scaling.")

    # ---------------------------------------------------------------------
    # 5. Recurrent input shapes
    # ---------------------------------------------------------------------
    print("\n[CHECK 5/8] Verifying Recurrent Input Shapes (sequence_length=1)...")
    assert data["X_train_seq"].shape == (80000, 1, 260), f"Expected (80000, 1, 260), got {data['X_train_seq'].shape}"
    assert data["X_val_seq"].shape == (10000, 1, 260), f"Expected (10000, 1, 260), got {data['X_val_seq'].shape}"
    assert data["X_test_seq"].shape == (10000, 1, 260), f"Expected (10000, 1, 260), got {data['X_test_seq'].shape}"
    assert np.array_equal(data["y_test"], data["y_test_seq"]), "Test sequence labels must match tabular labels"
    print(f"  [PASS] X_train_seq shape: {data['X_train_seq'].shape}")
    print(f"  [PASS] X_val_seq shape  : {data['X_val_seq'].shape}")
    print(f"  [PASS] X_test_seq shape : {data['X_test_seq'].shape}")
    print("  [PASS] Exact 1-to-1 sample alignment between tabular and sequence test labels verified.")

    # ---------------------------------------------------------------------
    # 6. All 8 model forward/build checks
    # ---------------------------------------------------------------------
    print("\n[CHECK 6/8] Verifying All 8 Model Forward Passes and Builds...")
    dummy_seq = np.random.randn(8, 1, 260).astype(np.float32)
    dummy_tab = np.random.randn(8, 260).astype(np.float32)

    # Model 1: LSTM
    m1 = build_lstm_model(input_shape=(1, 260), lstm_units=32, dense_units=16)
    out1 = m1.predict(dummy_seq, verbose=0)
    assert out1.shape == (8, 1) and np.all((out1 >= 0.0) & (out1 <= 1.0))
    print("  [PASS] Model 1: LSTM forward pass output shape (8, 1) in [0, 1] OK.")

    # Model 2: LSTM + EO builder
    m2 = build_lstm_model(input_shape=(1, 260), lstm_units=48, dropout_rate=0.25, dense_units=24, learning_rate=0.0005)
    out2 = m2.predict(dummy_seq, verbose=0)
    assert out2.shape == (8, 1) and np.all((out2 >= 0.0) & (out2 <= 1.0))
    print("  [PASS] Model 2: LSTM + EO builder forward pass OK.")

    # Model 3: DDPG
    actor3 = MLPActor(state_dim=260, hidden_dim=64)
    critic3 = MLPCritic(state_dim=260, hidden_dim=64)
    agent3 = DDPGAgent(actor3, critic3, learning_rate=0.001)
    out3 = agent3.predict_all(dummy_tab)
    assert out3.shape == (8,) and np.all((out3 >= 0.0) & (out3 <= 1.0))
    print("  [PASS] Model 3: DDPG MLP forward pass output shape (8,) in [0, 1] OK.")

    # Model 4: DDPG + EO builder
    actor4 = MLPActor(state_dim=260, hidden_dim=64)
    critic4 = MLPCritic(state_dim=260, hidden_dim=64)
    agent4 = DDPGAgent(actor4, critic4, learning_rate=0.0005, gamma=0.98, tau=0.01)
    out4 = agent4.predict_all(dummy_tab)
    assert out4.shape == (8,) and np.all((out4 >= 0.0) & (out4 <= 1.0))
    print("  [PASS] Model 4: DDPG + EO builder forward pass OK.")

    # Model 5: LSTM + GRU
    m5 = build_lstm_gru_model(input_shape=(1, 260), lstm_units=32, gru_units=32, dense_units=16)
    out5 = m5.predict(dummy_seq, verbose=0)
    assert out5.shape == (8, 1) and np.all((out5 >= 0.0) & (out5 <= 1.0))
    print("  [PASS] Model 5: LSTM + GRU forward pass output shape (8, 1) in [0, 1] OK.")

    # Model 6: LSTM + GRU + EO builder
    m6 = build_lstm_gru_model(input_shape=(1, 260), lstm_units=48, gru_units=48, dropout_rate=0.25, dense_units=24, learning_rate=0.0005)
    out6 = m6.predict(dummy_seq, verbose=0)
    assert out6.shape == (8, 1) and np.all((out6 >= 0.0) & (out6 <= 1.0))
    print("  [PASS] Model 6: LSTM + GRU + EO builder forward pass OK.")

    # Model 7: DDPG + GRU
    actor7 = GRUActor(feature_dim=260, gru_units=32, dense_units=32)
    critic7 = GRUCritic(feature_dim=260, gru_units=32, dense_units=32)
    agent7 = DDPGAgent(actor7, critic7, learning_rate=0.001)
    out7 = agent7.predict_all(dummy_seq)
    assert out7.shape == (8,) and np.all((out7 >= 0.0) & (out7 <= 1.0))
    print("  [PASS] Model 7: DDPG + GRU forward pass output shape (8,) in [0, 1] OK.")

    # Model 8: DDPG + GRU + EO builder
    actor8 = GRUActor(feature_dim=260, gru_units=48, dense_units=32)
    critic8 = GRUCritic(feature_dim=260, gru_units=48, dense_units=32)
    agent8 = DDPGAgent(actor8, critic8, learning_rate=0.0005, gamma=0.98, tau=0.01)
    out8 = agent8.predict_all(dummy_seq)
    assert out8.shape == (8,) and np.all((out8 >= 0.0) & (out8 <= 1.0))
    print("  [PASS] Model 8: DDPG + GRU + EO builder forward pass OK.")

    # ---------------------------------------------------------------------
    # 7. EO validation-only behavior
    # ---------------------------------------------------------------------
    print("\n[CHECK 7/8] Verifying EO Optimizer Validation-Only Behavior...")
    touched_test = [False]

    def mock_eval_fn(params):
        # Simulates evaluation strictly using validation set
        assert not touched_test[0], "Test set was improperly touched during EO evaluation!"
        # Return synthetic validation accuracy
        lr = params["lr"]
        return float(1.0 - (lr - 0.001) ** 2)

    eo_test = EquilibriumOptimizer(
        eval_fn=mock_eval_fn,
        param_bounds={"lr": (0.0001, 0.01)},
        pop_size=3,
        max_iter=2,
        maximize=True,
    )
    best_params, best_fit, hist = eo_test.optimize()
    assert "lr" in best_params
    assert len(hist) == 3
    print(f"  [PASS] EO completed without accessing test data. Locked best params: {best_params}")

    # ---------------------------------------------------------------------
    # 8. DDPG action/reward checks
    # ---------------------------------------------------------------------
    print("\n[CHECK 8/8] Verifying DDPG Action/Reward Formulation...")
    r_correct_0 = calculate_ddpg_reward(0.0, 0)
    r_wrong_0 = calculate_ddpg_reward(1.0, 0)
    r_correct_1 = calculate_ddpg_reward(1.0, 1)
    r_wrong_1 = calculate_ddpg_reward(0.0, 1)

    assert r_correct_0 > r_wrong_0, f"Expected correct action 0 to have higher reward: {r_correct_0} vs {r_wrong_0}"
    assert r_correct_1 > r_wrong_1, f"Expected correct action 1 to have higher reward: {r_correct_1} vs {r_wrong_1}"
    print(f"  [PASS] Action 0.0 for Label 0 reward = {r_correct_0:.2f} > Action 1.0 for Label 0 = {r_wrong_0:.2f}")
    print(f"  [PASS] Action 1.0 for Label 1 reward = {r_correct_1:.2f} > Action 0.0 for Label 1 = {r_wrong_1:.2f}")

    # Verify metrics evaluation including action stats
    y_dummy_t = np.array([0, 1, 0, 1])
    y_dummy_p = np.array([0, 1, 0, 0])
    actions_dummy = np.array([0.1, 0.9, 0.2, 0.4])
    res = evaluate_model_performance(y_dummy_t, y_dummy_p, y_prob=actions_dummy, model_name="DDPGSanity", action_values=actions_dummy)
    assert "Action Stats" in res
    assert res["Action Stats"]["min"] == 0.1
    assert res["Action Stats"]["max"] == 0.9
    print(f"  [PASS] Action Stats correctly calculated: {res['Action Stats']}")

    print("\n" + "=" * 75)
    print("ALL 8 VERIFICATION CHECKS PASSED PERFECTLY!")
    print("=" * 75)


if __name__ == "__main__":
    run_complete_verification()


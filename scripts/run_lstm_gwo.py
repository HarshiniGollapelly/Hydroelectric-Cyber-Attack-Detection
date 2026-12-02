"""
run_lstm_gwo.py - Scientifically Correct LSTM + GWO Pipeline

Baseline Architecture Preserved:
- Sequence Length: 10
- Input Shape: (10, 260)
- Architecture: Input -> LSTM(units) -> Dropout(rate) -> Dense(units, relu) -> Dense(1, sigmoid)
- External Hyperparameter Optimization via Grey Wolf Optimizer (GWO)
- Validation Loss used as GWO Fitness Function
- Untouched Test Set evaluated ONCE at the end
"""

import os
import sys
import gc
import json
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    matthews_corrcoef,
    classification_report
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ==========================================
# 1. CONFIGURATION & REPRODUCIBILITY
# ==========================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# GWO Configuration (Configurable at top)
N_WOLVES = 5
N_ITERATIONS = 3
GWO_EPOCHS = 3
FINAL_EPOCHS = 20
BATCH_SIZE = 128
THRESHOLD = 0.5

SEARCH_SPACE = {
    "lstm_units": (32, 128),
    "dropout_rate": (0.10, 0.50),
    "dense_units": (16, 64),
    "learning_rate": (0.0001, 0.001),
}
PARAM_KEYS = ["lstm_units", "dropout_rate", "dense_units", "learning_rate"]
LOWER_BOUNDS = np.array([SEARCH_SPACE[k][0] for k in PARAM_KEYS], dtype=np.float64)
UPPER_BOUNDS = np.array([SEARCH_SPACE[k][1] for k in PARAM_KEYS], dtype=np.float64)

print("=" * 70)
print("LSTM + GWO: SCIENTIFICALLY RIGOROUS HYPERPARAMETER OPTIMIZATION")
print("=" * 70)
print("Configuration:")
print(f"  Random Seed       : {SEED}")
print(f"  Wolves (Pop Size) : {N_WOLVES}")
print(f"  GWO Iterations    : {N_ITERATIONS}")
print(f"  GWO Epochs/Cand   : {GWO_EPOCHS}")
print(f"  Final Epochs      : {FINAL_EPOCHS}")
print(f"  Batch Size        : {BATCH_SIZE}")
print(f"  Classification Thr: {THRESHOLD}")

# ==========================================
# 2. DATASET LOADING & SPLIT
# ==========================================
dataset_path = "data/processed/cleaned_dataset.csv"
if not os.path.exists(dataset_path):
    dataset_path = "../data/processed/cleaned_dataset.csv"

df = pd.read_csv(dataset_path)
X = df.drop(columns=["Label"])
y = df["Label"]

train_end = 80000
val_end = 90000

X_train_raw = X.iloc[:train_end].to_numpy(dtype=np.float32)
y_train = y.iloc[:train_end].to_numpy(dtype=np.int32)

X_val_raw = X.iloc[train_end:val_end].to_numpy(dtype=np.float32)
y_val = y.iloc[train_end:val_end].to_numpy(dtype=np.int32)

X_test_raw = X.iloc[val_end:].to_numpy(dtype=np.float32)
y_test = y.iloc[val_end:].to_numpy(dtype=np.int32)

# Feature Scaling (Fit strictly on train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

# Sequence Generation (Sequence Length = 10)
SEQUENCE_LENGTH = 10
N_FEATURES = X_train_scaled.shape[1]

def create_sequences(X_data, y_data, sequence_length=10):
    X_seq, y_seq = [], []
    for i in range(sequence_length - 1, len(X_data)):
        X_seq.append(X_data[i - sequence_length + 1 : i + 1])
        y_seq.append(y_data[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.int32)

X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, SEQUENCE_LENGTH)
X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, SEQUENCE_LENGTH)
X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, SEQUENCE_LENGTH)

assert X_train_seq.shape == (79991, 10, 260), "Train sequence shape mismatch"
assert X_val_seq.shape == (9991, 10, 260), "Val sequence shape mismatch"
assert X_test_seq.shape == (9991, 10, 260), "Test sequence shape mismatch"
print("Sequence shapes verified: Train", X_train_seq.shape, "Val", X_val_seq.shape, "Test", X_test_seq.shape)

# ==========================================
# 3. BASELINE LSTM ARCHITECTURE BUILDER
# ==========================================
def build_lstm_model(lstm_units=64, dropout_rate=0.2, dense_units=32, learning_rate=0.001):
    """
    Exact baseline LSTM architecture.
    Structure: Input -> LSTM(units) -> Dropout(rate) -> Dense(units, relu) -> Dense(1, sigmoid)
    """
    model = Sequential([
        Input(shape=(SEQUENCE_LENGTH, N_FEATURES)),
        LSTM(int(lstm_units)),
        Dropout(float(dropout_rate)),
        Dense(int(dense_units), activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=Adam(learning_rate=float(learning_rate)),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ==========================================
# 4. GWO HYPERPARAMETER OPTIMIZATION
# ==========================================
def decode_position(position):
    clipped = np.clip(position, LOWER_BOUNDS, UPPER_BOUNDS)
    return {
        "lstm_units": int(round(clipped[0])),
        "dropout_rate": float(round(clipped[1], 4)),
        "dense_units": int(round(clipped[2])),
        "learning_rate": float(round(clipped[3], 8)),
    }

def evaluate_candidate(position, candidate_seed=SEED):
    params = decode_position(position)
    tf.keras.backend.clear_session()
    gc.collect()

    np.random.seed(candidate_seed)
    random.seed(candidate_seed)
    tf.random.set_seed(candidate_seed)

    candidate_model = build_lstm_model(
        lstm_units=params["lstm_units"],
        dropout_rate=params["dropout_rate"],
        dense_units=params["dense_units"],
        learning_rate=params["learning_rate"]
    )

    # Train strictly on training data
    candidate_model.fit(
        X_train_seq,
        y_train_seq,
        epochs=GWO_EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        shuffle=False
    )

    # Evaluate fitness strictly on validation data (Validation Loss minimized)
    val_loss, val_acc = candidate_model.evaluate(
        X_val_seq,
        y_val_seq,
        batch_size=BATCH_SIZE,
        verbose=0
    )
    fitness = float(val_loss)

    del candidate_model
    tf.keras.backend.clear_session()
    gc.collect()

    return fitness, float(val_acc), params

def gwo_optimize():
    print("\n" + "=" * 70)
    print("STARTING GREY WOLF OPTIMIZATION (GWO)")
    print("=" * 70)

    # Initialize population randomly within search space
    population = np.zeros((N_WOLVES, len(PARAM_KEYS)), dtype=np.float64)
    for i in range(N_WOLVES):
        for d in range(len(PARAM_KEYS)):
            population[i, d] = np.random.uniform(LOWER_BOUNDS[d], UPPER_BOUNDS[d])
        population[i, 0] = round(population[i, 0])
        population[i, 2] = round(population[i, 2])

    alpha_pos, beta_pos, delta_pos = None, None, None
    alpha_score, beta_score, delta_score = float("inf"), float("inf"), float("inf")
    alpha_params, beta_params, delta_params = None, None, None
    alpha_val_acc = 0.0

    history = []

    for iteration in range(N_ITERATIONS):
        print("\n" + "-" * 70)
        print(f"GWO ITERATION {iteration + 1} / {N_ITERATIONS}")
        print("-" * 70)

        iteration_results = []
        for wolf_idx in range(N_WOLVES):
            fitness, val_acc, candidate_params = evaluate_candidate(
                population[wolf_idx], candidate_seed=SEED + iteration * 10 + wolf_idx
            )
            iteration_results.append({
                "wolf_idx": wolf_idx + 1,
                "fitness": fitness,
                "val_acc": val_acc,
                "position": population[wolf_idx].copy(),
                "params": candidate_params
            })
            print(f"Wolf {wolf_idx + 1}/{N_WOLVES}")
            print(f"  Candidate Hyperparameters: {candidate_params}")
            print(f"  Validation Fitness (Loss) : {fitness:.6f} | Validation Accuracy: {val_acc:.6f}")

        # Sort current iteration results (lower fitness/val_loss is better)
        iteration_results.sort(key=lambda x: x["fitness"])

        # Update Alpha, Beta, Delta
        for res in iteration_results:
            f = res["fitness"]
            p = res["position"]
            param = res["params"]
            vacc = res["val_acc"]

            if f < alpha_score:
                delta_score, delta_pos, delta_params = beta_score, (None if beta_pos is None else beta_pos.copy()), beta_params
                beta_score, beta_pos, beta_params = alpha_score, (None if alpha_pos is None else alpha_pos.copy()), alpha_params
                alpha_score, alpha_pos, alpha_params, alpha_val_acc = f, p.copy(), param, vacc
            elif f < beta_score and f != alpha_score:
                delta_score, delta_pos, delta_params = beta_score, (None if beta_pos is None else beta_pos.copy()), beta_params
                beta_score, beta_pos, beta_params = f, p.copy(), param
            elif f < delta_score and f != alpha_score and f != beta_score:
                delta_score, delta_pos, delta_params = f, p.copy(), param

        if beta_pos is None:
            beta_pos = alpha_pos.copy()
            beta_score = alpha_score
            beta_params = alpha_params
        if delta_pos is None:
            delta_pos = alpha_pos.copy()
            delta_score = alpha_score
            delta_params = delta_params or alpha_params

        print(f"\nIteration {iteration + 1} Best (Alpha):")
        print(f"  Alpha Fitness (Val Loss): {alpha_score:.6f} | Val Accuracy: {alpha_val_acc:.6f}")
        print(f"  Alpha Hyperparameters   : {alpha_params}")

        history.append({
            "iteration": iteration + 1,
            "alpha_fitness": alpha_score,
            "alpha_val_accuracy": alpha_val_acc,
            "alpha_parameters": alpha_params.copy()
        })

        if iteration == N_ITERATIONS - 1:
            break

        # GWO position update for next iteration
        a = 2.0 - 2.0 * (iteration / max(1, N_ITERATIONS - 1))
        for i in range(N_WOLVES):
            new_pos = np.zeros_like(population[i])
            for d in range(len(PARAM_KEYS)):
                # Alpha component
                r1, r2 = np.random.random(), np.random.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[d] - population[i, d])
                X1 = alpha_pos[d] - A1 * D_alpha

                # Beta component
                r1, r2 = np.random.random(), np.random.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[d] - population[i, d])
                X2 = beta_pos[d] - A2 * D_beta

                # Delta component
                r1, r2 = np.random.random(), np.random.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[d] - population[i, d])
                X3 = delta_pos[d] - A3 * D_delta

                new_pos[d] = (X1 + X2 + X3) / 3.0

            new_pos = np.clip(new_pos, LOWER_BOUNDS, UPPER_BOUNDS)
            new_pos[0] = round(new_pos[0])
            new_pos[2] = round(new_pos[2])
            population[i] = new_pos

    print("\n" + "=" * 70)
    print("GWO OPTIMIZATION COMPLETE")
    print("=" * 70)
    print(f"Best Hyperparameters    : {alpha_params}")
    print(f"Best Validation Fitness : {alpha_score:.6f}")

    return {
        "best_parameters": alpha_params,
        "best_fitness": alpha_score,
        "best_val_accuracy": alpha_val_acc,
        "history": history
    }

# Run GWO
gwo_results = gwo_optimize()
best_params = gwo_results["best_parameters"]
best_val_loss = gwo_results["best_fitness"]

# Save GWO params
os.makedirs("output", exist_ok=True)
with open("output/lstm_gwo_params.json", "w", encoding="utf-8") as f:
    json.dump({
        "model": "LSTM + GWO",
        "best_hyperparameters": best_params,
        "best_validation_loss": float(best_val_loss),
        "history": gwo_results["history"]
    }, f, indent=2)
print("Saved best parameters to output/lstm_gwo_params.json")

# ==========================================
# 5. TRAIN FINAL MODEL WITH GWO PARAMETERS
# ==========================================
print("\n" + "=" * 70)
print("BUILDING FINAL LSTM + GWO MODEL")
print("=" * 70)
tf.keras.backend.clear_session()
gc.collect()

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

final_model = build_lstm_model(
    lstm_units=best_params["lstm_units"],
    dropout_rate=best_params["dropout_rate"],
    dense_units=best_params["dense_units"],
    learning_rate=best_params["learning_rate"]
)
final_model.summary()

print("\n" + "=" * 70)
print(f"TRAINING FINAL LSTM + GWO MODEL (EPOCHS = {FINAL_EPOCHS})")
print("=" * 70)
history = final_model.fit(
    X_train_seq,
    y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=FINAL_EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    shuffle=False
)

# Save final model
os.makedirs("models", exist_ok=True)
final_model.save("models/lstm_gwo_best.keras")
print("Saved final model to models/lstm_gwo_best.keras")

# ==========================================
# 6. FINAL EVALUATION ON UNTOUCHED TEST SET
# ==========================================
print("\n" + "=" * 70)
print("FINAL TEST EVALUATION (UNTOUCHED TEST SET)")
print("=" * 70)

y_prob = final_model.predict(X_test_seq, batch_size=BATCH_SIZE, verbose=0).ravel()
y_pred = (y_prob >= THRESHOLD).astype(int)

cm = confusion_matrix(y_test_seq, y_pred, labels=[0, 1])
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test_seq, y_pred)
precision = precision_score(y_test_seq, y_pred, zero_division=0)
recall = recall_score(y_test_seq, y_pred, zero_division=0)
f1 = f1_score(y_test_seq, y_pred, zero_division=0)
specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
mcc = matthews_corrcoef(y_test_seq, y_pred)
roc_auc = roc_auc_score(y_test_seq, y_prob)

print("=" * 70)
print("OFFICIAL MODEL EVALUATION - LSTM + GWO (UNTOUCHED TEST SET)")
print("=" * 70)
print(f"1. Accuracy    : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"2. Precision   : {precision:.4f}")
print(f"3. Recall      : {recall:.4f}")
print(f"4. F1 Score    : {f1:.4f}")
print(f"5. Specificity : {specificity:.4f}")
print(f"6. MCC         : {mcc:.4f}")
print(f"7. ROC-AUC     : {roc_auc:.4f}")

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)
print(cm)
print(f"True Negatives  (TN): {TN}")
print(f"False Positives (FP): {FP}")
print(f"False Negatives (FN): {FN}")
print(f"True Positives  (TP): {TP}")

actual_counts = {int(k): int(v) for k, v in zip(*np.unique(y_test_seq, return_counts=True))}
pred_counts = {int(k): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))}
print("\n" + "=" * 70)
print("CLASS DISTRIBUTIONS")
print("=" * 70)
print(f"Actual Distribution   : Class 0 (Normal): {actual_counts.get(0, 0)}, Class 1 (Attack): {actual_counts.get(1, 0)}")
print(f"Predicted Distribution: Class 0 (Normal): {pred_counts.get(0, 0)}, Class 1 (Attack): {pred_counts.get(1, 0)}")

print("\n" + "=" * 70)
print("CONTINUOUS PREDICTION STATISTICS (TEST PROBABILITIES)")
print("=" * 70)
print(f"Min probability    : {y_prob.min():.6e}")
print(f"Max probability    : {y_prob.max():.6f}")
print(f"Mean probability   : {y_prob.mean():.6f}")
print(f"Std probability    : {y_prob.std():.6f}")
print(f"Median probability : {np.median(y_prob):.6f}")

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(y_test_seq, y_pred, target_names=["Normal (0)", "Attack (1)"], digits=4, zero_division=0))

# ==========================================
# 7. BASELINE COMPARISON
# ==========================================
baseline_metrics = {
    "Accuracy": 0.9621,
    "Precision": 0.9509,
    "Recall": 0.9589,
    "F1 Score": 0.9549,
    "Specificity": 0.9644,
    "MCC": 0.9222,
    "ROC-AUC": 0.9947
}

gwo_metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Specificity": specificity,
    "MCC": mcc,
    "ROC-AUC": roc_auc
}

print("\n" + "=" * 68)
print("LSTM BASELINE vs LSTM + GWO (ON UNTOUCHED TEST SET)")
print("=" * 68)
print(f"{'Metric':<18} {'LSTM Baseline':<16} {'LSTM + GWO':<16} {'Delta':<10}")
print("-" * 68)
for metric in ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "MCC", "ROC-AUC"]:
    b_val = baseline_metrics[metric]
    g_val = gwo_metrics[metric]
    delta = g_val - b_val
    print(f"{metric:<18} {b_val:<16.4f} {g_val:<16.4f} {delta:+.4f}")
print("=" * 68)

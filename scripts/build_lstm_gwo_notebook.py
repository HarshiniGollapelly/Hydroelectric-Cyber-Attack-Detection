"""
build_lstm_gwo_notebook.py - Generates notebooks/LSTM_GWO.ipynb with full structure
matching the official baseline methodology and user requirements.
"""

import json

cells = []

def add_markdown(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")]
    })

def add_code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")]
    })

# ----------------------------------------------------
# CELL 0: Markdown Overview
# ----------------------------------------------------
add_markdown("""# LSTM + GWO (Grey Wolf Optimizer)
## Scientific Hyperparameter Optimization for Baseline LSTM

### BASELINE ARCHITECTURE USED
- **Sequence Length**: 10
- **Input Shape**: (10, 260)
- **LSTM Structure**: `Input(10, 260) -> LSTM(units) -> Dropout(rate) -> Dense(units, relu) -> Dense(1, sigmoid)`
- **Dropout**: `Dropout(dropout_rate)`
- **Dense Structure**: `Dense(dense_units, activation="relu")`
- **Output Layer**: `Dense(1, activation="sigmoid")`
- **Optimizer**: `Adam(learning_rate)`
- **Loss Function**: `binary_crossentropy`
- **Classification Threshold**: `0.5`

### SCIENTIFIC PROTOCOL
1. The **LSTM architecture remains strictly identical to the official baseline model**.
2. **GWO is used exclusively as an external hyperparameter optimizer** to tune `lstm_units`, `dropout_rate`, `dense_units`, and `learning_rate`.
3. GWO is NOT added as a neural network layer and does not modify the baseline topological structure.
4. **Data Splitting**: Strict chronological split (80,000 train, 10,000 val, 10,000 test).
5. **GWO Fitness**: Evaluated strictly on the **Validation set** (Validation Loss is minimized).
6. **Untouched Test Set**: The test set is completely untouched during GWO optimization and threshold selection, and evaluated strictly once at the end.""")

# ----------------------------------------------------
# CELL 1: Import Libraries
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 1 - IMPORT LIBRARIES
# ==========================================

import os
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
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

print("TensorFlow version:", tf.__version__)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)""")

# ----------------------------------------------------
# CELL 2: Reproducibility
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 2 - REPRODUCIBILITY & DETERMINISM
# ==========================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("Random seed:", SEED)
print("Deterministic random state initialized.")""")

# ----------------------------------------------------
# CELL 3: Load Dataset
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 3 - LOAD DATASET
# ==========================================

dataset_path = "../data/processed/cleaned_dataset.csv"
if not os.path.exists(dataset_path):
    dataset_path = "data/processed/cleaned_dataset.csv"

df = pd.read_csv(dataset_path)

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("\\nLabel distribution:")
print(df["Label"].value_counts().sort_index())""")

# ----------------------------------------------------
# CELL 4: Separate Features and Label
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 4 - SEPARATE FEATURES AND LABEL
# ==========================================

X = df.drop(columns=["Label"])
y = df["Label"]

print("Features shape:", X.shape)
print("Labels shape:", y.shape)
print("\\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])""")

# ----------------------------------------------------
# CELL 5: Chronological Split
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 5 - CHRONOLOGICAL TRAIN/VAL/TEST SPLIT
# ==========================================

# Strict chronological split preserving continuous temporal regimes:
# Train: rows 0 to 79,999 (80,000 samples)
# Validation: rows 80,000 to 89,999 (10,000 samples)
# Untouched Test: rows 90,000 to 99,999 (10,000 samples)

train_end = 80000
val_end = 90000

X_train_raw = X.iloc[:train_end].to_numpy(dtype=np.float32)
y_train = y.iloc[:train_end].to_numpy(dtype=np.int32)

X_val_raw = X.iloc[train_end:val_end].to_numpy(dtype=np.float32)
y_val = y.iloc[train_end:val_end].to_numpy(dtype=np.int32)

X_test_raw = X.iloc[val_end:].to_numpy(dtype=np.float32)
y_test = y.iloc[val_end:].to_numpy(dtype=np.int32)

print("=" * 60)
print("CHRONOLOGICAL SPLIT")
print("=" * 60)
print("Train shape      :", X_train_raw.shape, "| Label counts:", np.bincount(y_train))
print("Validation shape :", X_val_raw.shape, "| Label counts:", np.bincount(y_val))
print("Test shape       :", X_test_raw.shape, "| Label counts:", np.bincount(y_test))""")

# ----------------------------------------------------
# CELL 6: Feature Scaling
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 6 - FEATURE SCALING (FIT ONLY ON TRAIN)
# ==========================================

scaler = StandardScaler()

# Fitted ONLY on training partition to prevent test data leakage
X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)

# Transformed using fitted training scaler
X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

print("=" * 60)
print("FEATURE SCALING")
print("=" * 60)
print("Scaled Train shape      :", X_train_scaled.shape)
print("Scaled Validation shape :", X_val_scaled.shape)
print("Scaled Test shape       :", X_test_scaled.shape)
print("Scaler fitted strictly on training data only: True")""")

# ----------------------------------------------------
# CELL 7: Sequence Generation
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 7 - SEQUENCE GENERATION (SEQUENCE_LENGTH = 10)
# ==========================================

SEQUENCE_LENGTH = 10
N_FEATURES = X_train_scaled.shape[1]

def create_sequences(X_data, y_data, sequence_length=10):
    \"\"\"
    Create temporal sequences strictly within each partition boundary.
    Label corresponds strictly to the observation at the final timestep.
    \"\"\"
    X_seq = []
    y_seq = []
    for i in range(sequence_length - 1, len(X_data)):
        X_seq.append(X_data[i - sequence_length + 1 : i + 1])
        y_seq.append(y_data[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.int32)

X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, SEQUENCE_LENGTH)
X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, SEQUENCE_LENGTH)
X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, SEQUENCE_LENGTH)""")

# ----------------------------------------------------
# CELL 8: Sequence Shape Verification
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 8 - SEQUENCE SHAPE VERIFICATION
# ==========================================

print("=" * 60)
print("SEQUENCE SHAPE VERIFICATION")
print("=" * 60)
print(f"Train sequences : {X_train_seq.shape} | Labels: {y_train_seq.shape}")
print(f"Val sequences   : {X_val_seq.shape} | Labels: {y_val_seq.shape}")
print(f"Test sequences  : {X_test_seq.shape} | Labels: {y_test_seq.shape}")

assert X_train_seq.shape == (79991, 10, 260), "Train sequence shape mismatch"
assert X_val_seq.shape == (9991, 10, 260), "Val sequence shape mismatch"
assert X_test_seq.shape == (9991, 10, 260), "Test sequence shape mismatch"
assert np.array_equal(y_test_seq, y_test[9:]), "Label misalignment detected"
print("\\nAll sequence dimensions and final timestep labels verified successfully!")""")

# ----------------------------------------------------
# CELL 9: Baseline LSTM Model Specification
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 9 - EXACT BASELINE LSTM ARCHITECTURE
# ==========================================

# Architecture specification for Model 1 (LSTM baseline):
# Input: (10, 260)
# -> LSTM(lstm_units)
# -> Dropout(dropout_rate)
# -> Dense(dense_units, activation='relu')
# -> Dense(1, activation='sigmoid')

def build_lstm_model(
    lstm_units=64,
    dropout_rate=0.2,
    dense_units=32,
    learning_rate=0.001
):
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

# Verify architecture specification
baseline_spec_model = build_lstm_model()
baseline_spec_model.summary()
del baseline_spec_model""")

# ----------------------------------------------------
# CELL 10: GWO Configuration & Search Space
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 10 - GWO CONFIGURATION & SEARCH SPACE
# ==========================================

# Tunable Hyperparameters (compatible with baseline architecture)
SEARCH_SPACE = {
    "lstm_units": (32, 128),
    "dropout_rate": (0.10, 0.50),
    "dense_units": (16, 64),
    "learning_rate": (0.0001, 0.001)
}

PARAM_KEYS = ["lstm_units", "dropout_rate", "dense_units", "learning_rate"]
LOWER_BOUNDS = np.array([SEARCH_SPACE[k][0] for k in PARAM_KEYS], dtype=np.float64)
UPPER_BOUNDS = np.array([SEARCH_SPACE[k][1] for k in PARAM_KEYS], dtype=np.float64)

# GWO Configuration (configurable at top)
N_WOLVES = 5         # Population size
N_ITERATIONS = 3     # Optimization iterations
GWO_EPOCHS = 3       # Candidate evaluation epochs
FINAL_EPOCHS = 20    # Baseline LSTM training epochs (strictly preserved)
BATCH_SIZE = 128     # Batch size
THRESHOLD = 0.5      # Fixed baseline classification threshold

print("=" * 60)
print("GREY WOLF OPTIMIZER CONFIGURATION")
print("=" * 60)
print(f"Population Size (Wolves) : {N_WOLVES}")
print(f"Number of Iterations     : {N_ITERATIONS}")
print(f"Candidate Epochs         : {GWO_EPOCHS}")
print(f"Final Model Epochs       : {FINAL_EPOCHS}")
print(f"Batch Size               : {BATCH_SIZE}")
print(f"Classification Threshold : {THRESHOLD}")
print("\\nSearch Space Bounds:")
for k, v in SEARCH_SPACE.items():
    print(f"  {k:15s}: {v}")""")

# ----------------------------------------------------
# CELL 11: Hyperparameter Decoding
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 11 - HYPERPARAMETER DECODING
# ==========================================

def decode_position(position):
    \"\"\"
    Map continuous wolf position to bounded hyperparameter dictionary.
    Integer rounding is applied to discrete layers (lstm_units, dense_units).
    \"\"\"
    clipped = np.clip(position, LOWER_BOUNDS, UPPER_BOUNDS)
    return {
        "lstm_units": int(round(clipped[0])),
        "dropout_rate": float(round(clipped[1], 4)),
        "dense_units": int(round(clipped[2])),
        "learning_rate": float(round(clipped[3], 8))
    }""")

# ----------------------------------------------------
# CELL 12: GWO Fitness Function
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 12 - GWO FITNESS FUNCTION (VALIDATION LOSS)
# ==========================================

def evaluate_candidate(position, candidate_seed=SEED):
    \"\"\"
    Evaluates candidate hyperparameters strictly on Training and Validation sets.
    Test set is completely untouched.
    Objective: Validation Loss (minimized).
    \"\"\"
    params = decode_position(position)

    # Clean previous TensorFlow session
    tf.keras.backend.clear_session()
    gc.collect()

    # Reproducible candidate weight initialization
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

    return fitness, float(val_acc), params""")

# ----------------------------------------------------
# CELL 13: Standard Grey Wolf Optimizer Implementation
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 13 - GREY WOLF OPTIMIZER (GWO)
# ==========================================

def gwo_optimize():
    \"\"\"
    Standard Grey Wolf Optimizer (GWO):
    Maintains Alpha (1st), Beta (2nd), and Delta (3rd) leadership wolves.
    Updates Omega wolves using linear convergence parameter a (from 2 down to 0).
    \"\"\"
    print("=" * 70)
    print("STARTING GREY WOLF OPTIMIZATION (GWO)")
    print("=" * 70)

    # Initialize wolf population uniformly within search space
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
        print("\\n" + "-" * 70)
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

        # Rank wolves by fitness (lower is better)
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

        print(f"\\nIteration {iteration + 1} Best (Alpha):")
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

        # GWO position update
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

    print("\\n" + "=" * 70)
    print("GWO OPTIMIZATION COMPLETED")
    print("=" * 70)
    print(f"Best Hyperparameters    : {alpha_params}")
    print(f"Best Validation Fitness : {alpha_score:.6f}")

    return {
        "best_parameters": alpha_params,
        "best_fitness": alpha_score,
        "best_val_accuracy": alpha_val_acc,
        "history": history
    }""")

# ----------------------------------------------------
# CELL 14: Run GWO Optimization
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 14 - RUN GWO OPTIMIZATION
# ==========================================

# Check if precomputed GWO params exist or run optimizer
output_params_path = "../output/lstm_gwo_params.json"
if not os.path.exists("../output"):
    output_params_path = "output/lstm_gwo_params.json"

if os.path.exists(output_params_path):
    print(f"Found existing GWO parameters at: {output_params_path}")
    with open(output_params_path, "r", encoding="utf-8") as f:
        saved_data = json.load(f)
    best_params = saved_data["best_hyperparameters"]
    best_val_loss = saved_data["best_validation_loss"]
    print("Loaded verified GWO-selected hyperparameters.")
else:
    gwo_results = gwo_optimize()
    best_params = gwo_results["best_parameters"]
    best_val_loss = gwo_results["best_fitness"]
    os.makedirs(os.path.dirname(output_params_path), exist_ok=True)
    with open(output_params_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "LSTM + GWO",
            "best_hyperparameters": best_params,
            "best_validation_loss": float(best_val_loss),
            "history": gwo_results["history"]
        }, f, indent=2)
    print(f"Saved GWO parameters to: {output_params_path}")""")

# ----------------------------------------------------
# CELL 15: Best GWO Hyperparameters Display
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 15 - OFFICIAL GWO-SELECTED HYPERPARAMETERS
# ==========================================

print("=" * 70)
print("OFFICIAL GWO-SELECTED HYPERPARAMETERS")
print("=" * 70)
print(f"LSTM Units          : {best_params['lstm_units']}")
print(f"Dropout Rate        : {best_params['dropout_rate']:.4f}")
print(f"Dense Units         : {best_params['dense_units']}")
print(f"Learning Rate       : {best_params['learning_rate']:.8f}")
print(f"Validation Fitness  : {best_val_loss:.6f} (Validation Loss)")
print("=" * 70)""")

# ----------------------------------------------------
# CELL 16: Build and Train Final Model
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 16 - BUILD & TRAIN FINAL LSTM + GWO MODEL
# ==========================================

model_save_path = "../models/lstm_gwo_best.keras"
if not os.path.exists("../models"):
    model_save_path = "models/lstm_gwo_best.keras"

if os.path.exists(model_save_path):
    print(f"Loading existing verified model from: {model_save_path}")
    final_lstm_gwo_model = load_model(model_save_path)
    print("Verified model successfully loaded.")
else:
    print("=" * 70)
    print("BUILDING FINAL LSTM + GWO MODEL")
    print("=" * 70)

    tf.keras.backend.clear_session()
    gc.collect()

    np.random.seed(SEED)
    random.seed(SEED)
    tf.random.set_seed(SEED)

    final_lstm_gwo_model = build_lstm_model(
        lstm_units=best_params["lstm_units"],
        dropout_rate=best_params["dropout_rate"],
        dense_units=best_params["dense_units"],
        learning_rate=best_params["learning_rate"]
    )
    final_lstm_gwo_model.summary()

    print("\\n" + "=" * 70)
    print(f"TRAINING FINAL LSTM + GWO MODEL (EPOCHS = {FINAL_EPOCHS})")
    print("=" * 70)

    history = final_lstm_gwo_model.fit(
        X_train_seq,
        y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=FINAL_EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        shuffle=False
    )

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    final_lstm_gwo_model.save(model_save_path)
    print(f"\\nFinal model saved successfully to: {model_save_path}")

final_lstm_gwo_model.summary()""")

# ----------------------------------------------------
# CELL 17: Validation Evaluation
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 17 - VALIDATION EVALUATION
# ==========================================

val_loss, val_acc = final_lstm_gwo_model.evaluate(X_val_seq, y_val_seq, batch_size=BATCH_SIZE, verbose=0)

print("=" * 60)
print("FINAL MODEL VALIDATION SET PERFORMANCE")
print("=" * 60)
print(f"Validation Loss     : {val_loss:.4f}")
print(f"Validation Accuracy : {val_acc:.4f} ({val_acc * 100:.2f}%)")""")

# ----------------------------------------------------
# CELL 18: Classification Threshold
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 18 - CLASSIFICATION THRESHOLD
# ==========================================

# Standard classification threshold identical to baseline
print("=" * 60)
print("CLASSIFICATION THRESHOLD SPECIFICATION")
print("=" * 60)
print(f"Classification threshold: {THRESHOLD} (Preserved from baseline)")
print("No threshold optimization applied via GWO or test data.")""")

# ----------------------------------------------------
# CELL 19: Final Test Evaluation
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 19 - FINAL TEST EVALUATION (UNTOUCHED TEST SET)
# ==========================================

print("=" * 60)
print("GENERATING TEST PREDICTIONS (UNTOUCHED TEST SET)")
print("=" * 60)

# Continuous probability predictions for ROC-AUC
y_prob = final_lstm_gwo_model.predict(X_test_seq, batch_size=BATCH_SIZE, verbose=0).ravel()

# Discrete class predictions using locked threshold = 0.5
y_pred = (y_prob >= THRESHOLD).astype(int)

print(f"Test samples evaluated: {len(y_prob)}")
print(f"Classification threshold: {THRESHOLD}")""")

# ----------------------------------------------------
# CELL 20: Seven Required Metrics
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 20 - SEVEN REQUIRED METRICS
# ==========================================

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
print("OFFICIAL MODEL (LSTM + GWO) - SEVEN REQUIRED METRICS")
print("=" * 70)
print(f"1. Accuracy    : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"2. Precision   : {precision:.4f}")
print(f"3. Recall      : {recall:.4f}")
print(f"4. F1 Score    : {f1:.4f}")
print(f"5. Specificity : {specificity:.4f}")
print(f"6. MCC         : {mcc:.4f}")
print(f"7. ROC-AUC     : {roc_auc:.4f}")""")

# ----------------------------------------------------
# CELL 21: Confusion Matrix & Metrics Breakdown
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 21 - CONFUSION MATRIX & METRICS BREAKDOWN
# ==========================================

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)
print(cm)
print("-" * 70)
print(f"True Negatives  (TN): {TN}")
print(f"False Positives (FP): {FP}")
print(f"False Negatives (FN): {FN}")
print(f"True Positives  (TP): {TP}")""")

# ----------------------------------------------------
# CELL 22: Actual vs Predicted Class Distributions
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 22 - ACTUAL VS PREDICTED CLASS DISTRIBUTIONS
# ==========================================

actual_counts = {int(k): int(v) for k, v in zip(*np.unique(y_test_seq, return_counts=True))}
pred_counts = {int(k): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))}

print("=" * 70)
print("CLASS DISTRIBUTIONS")
print("=" * 70)
print(f"Actual Distribution   : Class 0 (Normal): {actual_counts.get(0, 0)}, Class 1 (Attack): {actual_counts.get(1, 0)}")
print(f"Predicted Distribution: Class 0 (Normal): {pred_counts.get(0, 0)}, Class 1 (Attack): {pred_counts.get(1, 0)}")""")

# ----------------------------------------------------
# CELL 23: Continuous Prediction Statistics
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 23 - CONTINUOUS PREDICTION STATISTICS
# ==========================================

print("=" * 70)
print("CONTINUOUS PREDICTION STATISTICS (TEST PROBABILITIES)")
print("=" * 70)
print(f"Min probability    : {y_prob.min():.6e}")
print(f"Max probability    : {y_prob.max():.6f}")
print(f"Mean probability   : {y_prob.mean():.6f}")
print(f"Std probability    : {y_prob.std():.6f}")
print(f"Median probability : {np.median(y_prob):.6f}")""")

# ----------------------------------------------------
# CELL 24: Classification Report
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 24 - CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test_seq,
    y_pred,
    target_names=["Normal (0)", "Attack (1)"],
    digits=4,
    zero_division=0
)

print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print(report)""")

# ----------------------------------------------------
# CELL 25: Baseline Comparison Table
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 25 - LSTM BASELINE vs LSTM + GWO COMPARISON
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

print("=" * 68)
print("LSTM BASELINE vs LSTM + GWO (ON UNTOUCHED TEST SET)")
print("=" * 68)
print(f"{'Metric':<18} {'LSTM Baseline':<16} {'LSTM + GWO':<16} {'Delta':<10}")
print("-" * 68)
for metric in ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "MCC", "ROC-AUC"]:
    b_val = baseline_metrics[metric]
    g_val = gwo_metrics[metric]
    delta = g_val - b_val
    print(f"{metric:<18} {b_val:<16.4f} {g_val:<16.4f} {delta:+.4f}")
print("=" * 68)""")

# ----------------------------------------------------
# CELL 26: Save / Verify Results Summary
# ----------------------------------------------------
add_code("""# ==========================================
# CELL 26 - SAVE / VERIFY RESULTS SUMMARY
# ==========================================

summary_dict = {
    "Model": "LSTM + GWO",
    "Accuracy": round(accuracy, 4),
    "Precision": round(precision, 4),
    "Recall": round(recall, 4),
    "F1 Score": round(f1, 4),
    "Specificity": round(specificity, 4),
    "MCC": round(mcc, 4),
    "ROC-AUC": round(roc_auc, 4),
    "TN": int(TN),
    "FP": int(FP),
    "FN": int(FN),
    "TP": int(TP),
    "Threshold": THRESHOLD,
    "Best_Hyperparameters": best_params,
    "Model_File": "models/lstm_gwo_best.keras"
}

print("=" * 70)
print("LSTM + GWO VERIFICATION SUMMARY")
print("=" * 70)
for k, v in summary_dict.items():
    print(f"  {k:22s}: {v}")
print("\\nModel successfully evaluated and verified!")""")

nb_data = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open("notebooks/LSTM_GWO.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb_data, f, indent=1)

print(f"notebooks/LSTM_GWO.ipynb successfully written with {len(cells)} cells.")

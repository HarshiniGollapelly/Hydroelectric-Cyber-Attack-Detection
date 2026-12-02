"""
recurrent_models.py - Implementations of Recurrent Neural Network Architectures:
1. LSTM
2. LSTM + EO
5. LSTM + GRU
6. LSTM + GRU + EO
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, Callback

import random
import gc
from src.eo_optimizer import EquilibriumOptimizer
from src.metrics import evaluate_model_performance
from src.gru_tuner import GRUHyperparameterTuner


class EpochProgressCallback(Callback):
    """Clean, unbuffered epoch-by-epoch progress logging for Keras."""
    def __init__(self, model_name="Model", total_epochs=12):
        super().__init__()
        self.model_name = model_name
        self.total_epochs = total_epochs
        self.epoch_start_time = None

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()
        print(f"  [{self.model_name}] Epoch {epoch + 1}/{self.total_epochs} starting...", flush=True)

    def on_epoch_end(self, epoch, logs=None):
        duration = time.time() - self.epoch_start_time if self.epoch_start_time else 0.0
        logs = logs or {}
        loss = logs.get("loss", 0.0)
        acc = logs.get("accuracy", 0.0)
        val_loss = logs.get("val_loss", 0.0)
        val_acc = logs.get("val_accuracy", 0.0)
        print(
            f"  [{self.model_name}] Epoch {epoch + 1}/{self.total_epochs} completed in {duration:.1f}s | "
            f"Loss: {loss:.4f} - Acc: {acc:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}",
            flush=True
        )


def build_lstm_model(input_shape=(1, 260), lstm_units=64, dropout_rate=0.2, dense_units=32, learning_rate=0.001):
    """Construct standard baseline LSTM model."""
    model = Sequential([
        Input(shape=input_shape),
        LSTM(lstm_units),
        Dropout(dropout_rate),
        Dense(dense_units, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_lstm_gru_model(input_shape=(1, 260), lstm_units=64, gru_units=64, dropout_rate=0.2, dense_units=32, learning_rate=0.001):
    """Construct hybrid LSTM + GRU model."""
    model = Sequential([
        Input(shape=input_shape),
        LSTM(lstm_units, return_sequences=True),
        GRU(gru_units),
        Dropout(dropout_rate),
        Dense(dense_units, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_and_eval_lstm(data, epochs=20, batch_size=128):
    """Train and evaluate Model 1: LSTM with canonical hyperparameters."""
    print("\n==================================================", flush=True)
    print("MODEL 1/8: LSTM", flush=True)
    print("==================================================", flush=True)
    print("Starting training...", flush=True)

    np.random.seed(42)
    tf.random.set_seed(42)

    input_shape = (data["X_train_seq"].shape[1], data["X_train_seq"].shape[2])
    model = build_lstm_model(input_shape=input_shape, lstm_units=64, dropout_rate=0.2, dense_units=32, learning_rate=0.001)

    progress_cb = EpochProgressCallback(model_name="LSTM", total_epochs=epochs)

    start_time = time.time()
    history = model.fit(
        data["X_train_seq"], data["y_train_seq"],
        validation_data=(data["X_val_seq"], data["y_val_seq"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[progress_cb],
        verbose=0
    )
    train_duration = (time.time() - start_time) / 60
    print(f"LSTM training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    print("Starting test evaluation on untouched test set...", flush=True)
    y_prob = model.predict(data["X_test_seq"], batch_size=batch_size, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = evaluate_model_performance(data["y_test_seq"], y_pred, y_prob=y_prob, model_name="LSTM")
    metrics["history"] = history.history
    metrics["training_time_min"] = round(train_duration, 2)
    
    os.makedirs("models", exist_ok=True)
    model.save("models/01_lstm_best.keras")
    print("  [SAVED] Model weights saved to models/01_lstm_best.keras", flush=True)
    print("LSTM evaluation completed.", flush=True)
    return model, metrics


def train_and_eval_lstm_eo(data, eo_pop=4, eo_iter=2, candidate_epochs=3, final_epochs=20, batch_size=128):
    """Optimize and evaluate Model 2: LSTM + EO."""
    print("\n==================================================", flush=True)
    print("MODEL 2/8: LSTM + EO", flush=True)
    print("==================================================", flush=True)
    print("Starting EO hyperparameter optimization...", flush=True)

    input_shape = (data["X_train_seq"].shape[1], data["X_train_seq"].shape[2])

    param_bounds = {
        "lstm_units": (32, 128),
        "dropout_rate": (0.10, 0.50),
        "dense_units": (16, 64),
        "learning_rate": (-9.21, -6.90),
    }
    param_types = {
        "lstm_units": int,
        "dropout_rate": float,
        "dense_units": int,
        "learning_rate": "log_float",
    }

    cand_counter = [0]

    def eval_candidate(params):
        cand_counter[0] += 1
        cand_model = build_lstm_model(
            input_shape=input_shape,
            lstm_units=params["lstm_units"],
            dropout_rate=params["dropout_rate"],
            dense_units=params["dense_units"],
            learning_rate=params["learning_rate"],
        )
        cand_model.fit(
            data["X_train_seq"], data["y_train_seq"],
            validation_data=(data["X_val_seq"], data["y_val_seq"]),
            epochs=candidate_epochs,
            batch_size=batch_size,
            verbose=0,
        )
        val_loss, val_acc = cand_model.evaluate(data["X_val_seq"], data["y_val_seq"], verbose=0)
        return float(val_acc)

    eo = EquilibriumOptimizer(
        eval_fn=eval_candidate,
        param_bounds=param_bounds,
        param_types=param_types,
        pop_size=eo_pop,
        max_iter=eo_iter,
        maximize=True,
    )
    initial_cand = {
        "lstm_units": 64,
        "dropout_rate": 0.20,
        "dense_units": 32,
        "learning_rate": float(np.log(0.001)),
    }
    best_params, best_fit, eo_history = eo.optimize(initial_candidate=initial_cand)

    print(f"\nBest parameters found: {best_params}", flush=True)
    print("Training final LSTM + EO model with locked parameters...", flush=True)

    final_model = build_lstm_model(
        input_shape=input_shape,
        lstm_units=best_params["lstm_units"],
        dropout_rate=best_params["dropout_rate"],
        dense_units=best_params["dense_units"],
        learning_rate=best_params["learning_rate"],
    )
    early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    progress_cb = EpochProgressCallback(model_name="LSTM + EO", total_epochs=final_epochs)

    start_time = time.time()
    final_history = final_model.fit(
        data["X_train_seq"], data["y_train_seq"],
        validation_data=(data["X_val_seq"], data["y_val_seq"]),
        epochs=final_epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, progress_cb],
        verbose=0,
    )
    train_duration = (time.time() - start_time) / 60
    print(f"Final LSTM + EO training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    # Threshold optimization strictly on validation predictions
    val_prob = final_model.predict(data["X_val_seq"], batch_size=batch_size, verbose=0).ravel()
    candidate_thresholds = np.arange(0.30, 0.71, 0.05)
    best_thresh = 0.5
    best_val_f1 = -1.0
    for th in candidate_thresholds:
        th_pred = (val_prob >= th).astype(int)
        th_f1 = float(f1_score(data["y_val_seq"], th_pred, zero_division=0))
        if th_f1 > best_val_f1:
            best_val_f1 = th_f1
            best_thresh = round(float(th), 2)
    locked_threshold = best_thresh
    print(f"  [THRESHOLD] Validation threshold locked at {locked_threshold:.2f} (Val F1: {best_val_f1:.4f})", flush=True)

    print("Starting test evaluation on untouched test set...", flush=True)
    y_prob = final_model.predict(data["X_test_seq"], batch_size=batch_size, verbose=0).ravel()
    y_pred = (y_prob >= locked_threshold).astype(int)

    metrics = evaluate_model_performance(data["y_test_seq"], y_pred, y_prob=y_prob, model_name="LSTM + EO")
    metrics["history"] = final_history.history
    metrics["eo_history"] = eo_history
    metrics["best_hyperparameters"] = best_params
    metrics["validation_fitness"] = float(best_fit)
    metrics["locked_threshold"] = locked_threshold
    metrics["training_time_min"] = round(train_duration, 2)
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    final_model.save("models/02_lstm_eo_best.keras")
    print("  [SAVED] Model weights saved to models/02_lstm_eo_best.keras", flush=True)

    with open("output/02_lstm_eo_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_hyperparameters": best_params,
            "validation_fitness": float(best_fit),
            "locked_threshold": locked_threshold,
            "eo_history": eo_history,
        }, f, indent=2)
    print("  [SAVED] EO parameters saved to output/02_lstm_eo_params.json", flush=True)

    print("LSTM + EO evaluation completed.", flush=True)
    return final_model, metrics


def train_and_eval_lstm_gru(data, n_initial=4, n_gru=4, candidate_epochs=3, final_epochs=20, batch_size=128):
    """
    Train and evaluate Model 5: LSTM + GRU.
    Methodology:
    - GRU is used ONLY to tune the LSTM hyperparameters.
    - The final prediction model is LSTM-only (build_lstm_model).
    - GRU is NOT a layer in the final prediction model.
    """
    print("\n==================================================", flush=True)
    print("MODEL 5/8: LSTM + GRU (GRU Hyperparameter Controller -> LSTM-Only Classifier)", flush=True)
    print("==================================================", flush=True)
    print("Starting GRU-guided hyperparameter tuning for LSTM...", flush=True)

    input_shape = (data["X_train_seq"].shape[1], data["X_train_seq"].shape[2])
    tuner = GRUHyperparameterTuner(seed=42)

    # Initial diverse candidate set
    initial_candidates = [
        {"lstm_units": 64, "dropout_rate": 0.20, "dense_units": 32, "learning_rate": 0.001},     # Baseline
        {"lstm_units": 96, "dropout_rate": 0.30, "dense_units": 48, "learning_rate": 0.0005},    # High capacity
        {"lstm_units": 48, "dropout_rate": 0.15, "dense_units": 24, "learning_rate": 0.0003},    # Compact
        {"lstm_units": 80, "dropout_rate": 0.40, "dense_units": 32, "learning_rate": 0.0002},    # Regularized
    ]

    # Evaluate initial candidates
    print(f"\n[GRU Tuner] Evaluating {len(initial_candidates)} initial LSTM candidates...", flush=True)
    for idx, params in enumerate(initial_candidates, start=1):
        cand_seed = 42 + idx
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        tf.random.set_seed(cand_seed)

        print(f"  [Init Cand {idx}/{len(initial_candidates)}] Params: {params} (Seed: {cand_seed})", flush=True)
        cand_model = build_lstm_model(
            input_shape=input_shape,
            lstm_units=params["lstm_units"],
            dropout_rate=params["dropout_rate"],
            dense_units=params["dense_units"],
            learning_rate=params["learning_rate"],
        )
        cand_model.fit(
            data["X_train_seq"], data["y_train_seq"],
            validation_data=(data["X_val_seq"], data["y_val_seq"]),
            epochs=candidate_epochs,
            batch_size=batch_size,
            verbose=0,
        )
        val_loss, val_acc = cand_model.evaluate(data["X_val_seq"], data["y_val_seq"], verbose=0)
        tuner.record_trial(params, val_loss=val_loss, val_acc=val_acc, trial_type="Initial")
        print(f"      -> Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}", flush=True)
        del cand_model
        gc.collect()

    # GRU-guided tuning loop
    print(f"\n[GRU Tuner] Starting {n_gru} GRU-guided proposal iterations...", flush=True)
    for it in range(1, n_gru + 1):
        # 1. Train GRU controller on accumulated history
        controller_loss = tuner.train_controller_on_history(epochs=25)
        
        # 2. Propose new candidate using GRU
        proposed_params = tuner.propose_candidate(exploration_noise=0.08 / it)
        cand_seed = 100 + it
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        tf.random.set_seed(cand_seed)

        print(f"  [GRU Iter {it}/{n_gru}] GRU Proposed: {proposed_params} (Seed: {cand_seed}, Loss: {controller_loss:.5f})", flush=True)

        # 3. Evaluate proposed candidate on validation data
        cand_model = build_lstm_model(
            input_shape=input_shape,
            lstm_units=proposed_params["lstm_units"],
            dropout_rate=proposed_params["dropout_rate"],
            dense_units=proposed_params["dense_units"],
            learning_rate=proposed_params["learning_rate"],
        )
        cand_model.fit(
            data["X_train_seq"], data["y_train_seq"],
            validation_data=(data["X_val_seq"], data["y_val_seq"]),
            epochs=candidate_epochs,
            batch_size=batch_size,
            verbose=0,
        )
        val_loss, val_acc = cand_model.evaluate(data["X_val_seq"], data["y_val_seq"], verbose=0)
        tuner.record_trial(proposed_params, val_loss=val_loss, val_acc=val_acc, trial_type="GRU-Guided")
        print(f"      -> Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}", flush=True)
        del cand_model
        gc.collect()

    best_params, best_val_acc, best_trial = tuner.get_best_configuration()
    print(f"\n[GRU Tuner Complete] Best Hyperparameters: {best_params}", flush=True)
    print(f"  Best Validation Accuracy: {best_val_acc:.4f} (Val Loss: {best_trial['val_loss']:.4f})", flush=True)

    # Final Model 5 Training (LSTM-only!)
    print("\nTraining final Model 5 LSTM-only model with GRU-selected parameters...", flush=True)
    tf.keras.backend.clear_session()
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    final_model = build_lstm_model(
        input_shape=input_shape,
        lstm_units=best_params["lstm_units"],
        dropout_rate=best_params["dropout_rate"],
        dense_units=best_params["dense_units"],
        learning_rate=best_params["learning_rate"],
    )
    early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    progress_cb = EpochProgressCallback(model_name="LSTM + GRU (Final LSTM)", total_epochs=final_epochs)

    start_time = time.time()
    final_history = final_model.fit(
        data["X_train_seq"], data["y_train_seq"],
        validation_data=(data["X_val_seq"], data["y_val_seq"]),
        epochs=final_epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, progress_cb],
        verbose=0,
    )
    train_duration = (time.time() - start_time) / 60
    print(f"Final Model 5 training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    # Evaluate untouched test set exactly once at fixed threshold 0.50
    print("Starting test evaluation on untouched test set...", flush=True)
    y_prob = final_model.predict(data["X_test_seq"], batch_size=batch_size, verbose=0).ravel()
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = evaluate_model_performance(data["y_test_seq"], y_pred, y_prob=y_prob, model_name="LSTM + GRU")
    metrics["history"] = final_history.history
    metrics["best_hyperparameters"] = best_params
    metrics["validation_fitness"] = float(best_val_acc)
    metrics["validation_loss"] = float(best_trial["val_loss"])
    metrics["locked_threshold"] = 0.50
    metrics["training_time_min"] = round(train_duration, 2)
    metrics["tuning_history"] = tuner.trials

    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    final_model.save("models/05_lstm_gru_best.keras")
    print("  [SAVED] Final LSTM-only model saved to models/05_lstm_gru_best.keras", flush=True)

    with open("output/05_lstm_gru_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_type": "LSTM (Tuned via GRU Controller)",
            "final_architecture": "LSTM-only",
            "best_hyperparameters": best_params,
            "validation_fitness": float(best_val_acc),
            "validation_loss": float(best_trial["val_loss"]),
            "locked_threshold": 0.50,
            "tuning_history": tuner.trials,
        }, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print("  [SAVED] Parameters and tuning log saved to output/05_lstm_gru_params.json", flush=True)

    return final_model, metrics


def train_and_eval_lstm_gru_eo(data, initial_params=None, eo_pop=4, eo_iter=2, candidate_epochs=3, final_epochs=20, batch_size=128):
    """
    Optimize and evaluate Model 6: LSTM + GRU + EO.
    Methodology:
    - Starts from Model 5's GRU-selected best LSTM configuration.
    - Uses Equilibrium Optimizer (EO) to refine ONLY the LSTM hyperparameters:
        lstm_units, dropout_rate, dense_units, learning_rate.
    - Candidate evaluations evaluate fresh LSTM-only models on validation data with deterministic seeds.
    - Final prediction model is LSTM-only.
    - NO GRU and NO EO layers in the final prediction model.
    """
    print("\n==================================================", flush=True)
    print("MODEL 6/8: LSTM + GRU + EO (GRU Init -> EO Refinement -> Final LSTM-Only)", flush=True)
    print("==================================================", flush=True)

    input_shape = (data["X_train_seq"].shape[1], data["X_train_seq"].shape[2])

    # 1. Load Model 5's GRU-selected hyperparameters
    if initial_params is None:
        params_path = "output/05_lstm_gru_params.json"
        if os.path.exists(params_path):
            with open(params_path, "r", encoding="utf-8") as f:
                p_data = json.load(f)
            initial_params = p_data["best_hyperparameters"]
            print(f"[INIT] Loaded Model 5 GRU-selected hyperparameters: {initial_params}", flush=True)
        else:
            raise FileNotFoundError(f"Model 5 hyperparameters not found at {params_path}. Run Model 5 first!")

    # 2. EO Search Space (Strictly the 4 LSTM hyperparameters!)
    param_bounds = {
        "lstm_units": (32, 128),
        "dropout_rate": (0.10, 0.50),
        "dense_units": (16, 64),
        "learning_rate": (float(np.log(0.0001)), float(np.log(0.001))),
    }
    param_types = {
        "lstm_units": int,
        "dropout_rate": float,
        "dense_units": int,
        "learning_rate": "log_float",
    }

    # Initial candidate in EO format
    eo_initial_cand = {
        "lstm_units": int(initial_params["lstm_units"]),
        "dropout_rate": float(initial_params["dropout_rate"]),
        "dense_units": int(initial_params["dense_units"]),
        "learning_rate": float(np.log(initial_params["learning_rate"])),
    }

    # Deterministic candidate evaluation function
    def eval_candidate(params, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        cand_model = build_lstm_model(
            input_shape=input_shape,
            lstm_units=params["lstm_units"],
            dropout_rate=params["dropout_rate"],
            dense_units=params["dense_units"],
            learning_rate=params["learning_rate"],
        )
        cand_model.fit(
            data["X_train_seq"], data["y_train_seq"],
            validation_data=(data["X_val_seq"], data["y_val_seq"]),
            epochs=candidate_epochs,
            batch_size=batch_size,
            verbose=0,
        )
        val_loss, val_acc = cand_model.evaluate(data["X_val_seq"], data["y_val_seq"], verbose=0)
        del cand_model
        gc.collect()
        return float(val_acc)

    print("Starting Equilibrium Optimizer refinement from GRU configuration...", flush=True)
    eo = EquilibriumOptimizer(
        eval_fn=eval_candidate,
        param_bounds=param_bounds,
        param_types=param_types,
        pop_size=eo_pop,
        max_iter=eo_iter,
        seed=42,
        maximize=True,
    )
    best_params, best_fit, eo_history = eo.optimize(initial_candidate=eo_initial_cand)

    print(f"\nBest refined parameters found: {best_params}", flush=True)
    print(f"Validation fitness (accuracy): {best_fit:.5f}", flush=True)

    # 3. Final Model 6 Training (LSTM-only!)
    print("\nTraining final Model 6 LSTM-only model with locked refined parameters...", flush=True)
    tf.keras.backend.clear_session()
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    final_model = build_lstm_model(
        input_shape=input_shape,
        lstm_units=best_params["lstm_units"],
        dropout_rate=best_params["dropout_rate"],
        dense_units=best_params["dense_units"],
        learning_rate=best_params["learning_rate"],
    )
    early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    progress_cb = EpochProgressCallback(model_name="LSTM + GRU + EO (Final LSTM)", total_epochs=final_epochs)

    start_time = time.time()
    final_history = final_model.fit(
        data["X_train_seq"], data["y_train_seq"],
        validation_data=(data["X_val_seq"], data["y_val_seq"]),
        epochs=final_epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, progress_cb],
        verbose=0,
    )
    train_duration = (time.time() - start_time) / 60
    print(f"Final Model 6 training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    # Evaluate untouched test set exactly once at fixed threshold 0.50
    print("Starting test evaluation on untouched test set...", flush=True)
    y_prob = final_model.predict(data["X_test_seq"], batch_size=batch_size, verbose=0).ravel()
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = evaluate_model_performance(data["y_test_seq"], y_pred, y_prob=y_prob, model_name="LSTM + GRU + EO")
    metrics["history"] = final_history.history
    metrics["eo_history"] = eo_history
    metrics["all_evaluations"] = getattr(eo, "all_evaluations", [])
    metrics["best_hyperparameters"] = best_params
    metrics["validation_fitness"] = float(best_fit)
    metrics["locked_threshold"] = 0.50
    metrics["training_time_min"] = round(train_duration, 2)
    metrics["initial_gru_params"] = initial_params

    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    final_model.save("models/06_lstm_gru_eo_best.keras")
    print("  [SAVED] Final LSTM-only model saved to models/06_lstm_gru_eo_best.keras", flush=True)

    with open("output/06_lstm_gru_eo_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_type": "LSTM (Tuned via GRU Controller + EO Refinement)",
            "final_architecture": "LSTM-only",
            "initial_gru_hyperparameters": initial_params,
            "best_hyperparameters": best_params,
            "validation_fitness": float(best_fit),
            "locked_threshold": 0.50,
            "eo_history": eo_history,
            "all_evaluations": getattr(eo, "all_evaluations", []),
        }, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print("  [SAVED] Refined parameters and EO history saved to output/06_lstm_gru_eo_params.json", flush=True)

    return final_model, metrics

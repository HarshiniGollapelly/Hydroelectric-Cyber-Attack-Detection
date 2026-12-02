"""
gru_tuner.py - Gated Recurrent Unit (GRU) Controller for LSTM Hyperparameter Optimization.

Methodology:
- The GRU controller acts as a meta-learning optimizer.
- It is NOT part of the classification model.
- The classification model is strictly LSTM-only:
    Input -> LSTM -> Dropout -> Dense -> Dense(1, Sigmoid).
- The GRU controller ingests sequential histories of previous trials:
    (hyperparameter_vector_t, validation_performance_t)
  and uses its recurrent hidden state to propose subsequent high-performing LSTM hyperparameters.
"""

import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam

class GRUHyperparameterTuner:
    """
    Recurrent GRU Meta-Optimizer that learns from hyperparameter trial trajectories
    to propose refined LSTM hyperparameter configurations.
    """
    def __init__(
        self,
        param_bounds=None,
        history_seq_len=3,
        gru_units=32,
        seed=42
    ):
        self.param_bounds = param_bounds or {
            "lstm_units": (32, 128),
            "dropout_rate": (0.10, 0.50),
            "dense_units": (16, 64),
            "learning_rate": (0.0001, 0.001),  # log space bounds handled internally
        }
        self.history_seq_len = history_seq_len
        self.gru_units = gru_units
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        # Trial history stores records of:
        # dict(params=..., normalized_vec=..., val_loss=..., val_acc=..., score=..., trial_type=...)
        self.trials = []
        self.controller = self._build_controller()

    def _build_controller(self):
        """
        Builds the GRU Controller network.
        Input: (batch_size, seq_len, 5) -> 4 normalized hyperparams + 1 validation score
        Output: (batch_size, 4) -> 4 normalized hyperparams in [0, 1]
        """
        tf.random.set_seed(self.seed)
        inputs = Input(shape=(self.history_seq_len, 5), name="history_sequence")
        x = GRU(self.gru_units, return_sequences=False, name="gru_controller")(inputs)
        x = Dense(32, activation="relu", name="controller_dense")(x)
        outputs = Dense(4, activation="sigmoid", name="proposed_hyperparams")(x)
        
        model = Model(inputs=inputs, outputs=outputs, name="GRU_Tuning_Controller")
        model.compile(optimizer=Adam(learning_rate=0.01), loss="mse")
        return model

    def normalize_params(self, params):
        """Maps parameter dict to continuous [0, 1]^4 vector."""
        u1 = (params["lstm_units"] - 32.0) / (128.0 - 32.0)
        u2 = (params["dropout_rate"] - 0.10) / (0.50 - 0.10)
        u3 = (params["dense_units"] - 16.0) / (64.0 - 16.0)
        
        # Log-scale normalization for learning rate
        log_lr = np.log(params["learning_rate"])
        log_min = np.log(0.0001)
        log_max = np.log(0.001)
        u4 = (log_lr - log_min) / (log_max - log_min)
        
        return np.clip(np.array([u1, u2, u3, u4], dtype=np.float32), 0.0, 1.0)

    def denormalize_params(self, vec):
        """Maps continuous [0, 1]^4 vector back to real parameter bounds."""
        vec = np.clip(vec, 0.0, 1.0)
        lstm_units = int(np.round(32.0 + vec[0] * (128.0 - 32.0)))
        dropout_rate = float(np.round(0.10 + vec[1] * (0.50 - 0.10), 4))
        dense_units = int(np.round(16.0 + vec[2] * (64.0 - 16.0)))
        
        log_min = np.log(0.0001)
        log_max = np.log(0.001)
        log_lr = log_min + vec[3] * (log_max - log_min)
        learning_rate = float(np.exp(log_lr))
        
        return {
            "lstm_units": int(np.clip(lstm_units, 32, 128)),
            "dropout_rate": float(np.clip(dropout_rate, 0.10, 0.50)),
            "dense_units": int(np.clip(dense_units, 16, 64)),
            "learning_rate": float(np.clip(learning_rate, 0.0001, 0.001)),
        }

    def record_trial(self, params, val_loss, val_acc, trial_type="Initial"):
        """Records an evaluated hyperparameter candidate and its validation performance."""
        norm_vec = self.normalize_params(params)
        # Higher score is better: accuracy is primary, with loss bonus
        score = float(val_acc)
        
        record = {
            "trial_id": len(self.trials) + 1,
            "params": params,
            "norm_vec": norm_vec.tolist(),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "score": score,
            "trial_type": trial_type,
        }
        self.trials.append(record)
        return record

    def train_controller_on_history(self, epochs=25):
        """
        Trains the GRU controller on sequential sub-histories.
        Inputs: sub-sequences of past trials.
        Targets: best observed hyperparameter configurations among top performers.
        """
        if len(self.trials) < 2:
            return 0.0  # Not enough history to train sequence model

        X_train = []
        y_train = []

        # Prepare temporal sliding windows from history
        # Each trial observation has 5 features: [u1, u2, u3, u4, score]
        observations = []
        for t in self.trials:
            feat = np.append(t["norm_vec"], t["score"])
            observations.append(feat)
        observations = np.array(observations, dtype=np.float32)

        # Identify top-performing trials (e.g. above median or top candidate)
        scores = np.array([t["score"] for t in self.trials])
        best_idx = np.argmax(scores)
        best_target = self.trials[best_idx]["norm_vec"]

        # Construct training samples
        for i in range(1, len(self.trials) + 1):
            sub_seq = observations[:i]
            if len(sub_seq) < self.history_seq_len:
                # Pad earlier timesteps with first observation
                pad_len = self.history_seq_len - len(sub_seq)
                padding = np.tile(sub_seq[0], (pad_len, 1))
                seq = np.vstack([padding, sub_seq])
            else:
                seq = sub_seq[-self.history_seq_len:]
            
            # Target is the best configuration among trials seen so far
            sub_scores = scores[:i]
            sub_best_idx = np.argmax(sub_scores)
            target = self.trials[sub_best_idx]["norm_vec"]
            
            X_train.append(seq)
            y_train.append(target)

        X_train = np.array(X_train, dtype=np.float32)
        y_train = np.array(y_train, dtype=np.float32)

        history = self.controller.fit(X_train, y_train, epochs=epochs, verbose=0, batch_size=min(4, len(X_train)))
        final_loss = float(history.history["loss"][-1])
        return final_loss

    def propose_candidate(self, exploration_noise=0.08):
        """
        Uses the trained GRU controller to generate a new hyperparameter candidate
        conditioned on the complete history trajectory.
        """
        if len(self.trials) == 0:
            # Fallback baseline
            return {
                "lstm_units": 64,
                "dropout_rate": 0.20,
                "dense_units": 32,
                "learning_rate": 0.001
            }

        # Build current history sequence
        observations = []
        for t in self.trials:
            feat = np.append(t["norm_vec"], t["score"])
            observations.append(feat)
        observations = np.array(observations, dtype=np.float32)

        if len(observations) < self.history_seq_len:
            pad_len = self.history_seq_len - len(observations)
            padding = np.tile(observations[0], (pad_len, 1))
            current_seq = np.vstack([padding, observations])
        else:
            current_seq = observations[-self.history_seq_len:]

        current_seq = np.expand_dims(current_seq, axis=0) # (1, seq_len, 5)

        # GRU forward pass
        pred_vec = self.controller.predict(current_seq, verbose=0)[0]

        # Add exploration noise to prevent premature collapse
        if exploration_noise > 0:
            noise = self.rng.normal(0, exploration_noise, size=pred_vec.shape)
            pred_vec = np.clip(pred_vec + noise, 0.0, 1.0)

        proposed_params = self.denormalize_params(pred_vec)
        return proposed_params

    def get_best_configuration(self):
        """Returns the trial with the highest validation score."""
        if not self.trials:
            return None, -1.0
        scores = [t["score"] for t in self.trials]
        best_idx = int(np.argmax(scores))
        best_trial = self.trials[best_idx]
        return best_trial["params"], best_trial["score"], best_trial


class DDPGGRUHyperparameterTuner:
    """
    Recurrent GRU Meta-Optimizer that learns from hyperparameter trial trajectories
    to propose refined DDPG hyperparameter configurations.

    Tuned Parameters:
    - learning_rate: [0.0001, 0.001] (log scale)
    - batch_size:    [64, 256] (integer)
    - gamma:         [0.90, 0.999] (continuous float)
    - tau:           [0.001, 0.01] (continuous float)
    """
    def __init__(
        self,
        param_bounds=None,
        history_seq_len=3,
        gru_units=32,
        seed=42
    ):
        self.param_bounds = param_bounds or {
            "learning_rate": (0.0001, 0.001),
            "batch_size": (64, 256),
            "gamma": (0.90, 0.999),
            "tau": (0.001, 0.01),
        }
        self.history_seq_len = history_seq_len
        self.gru_units = gru_units
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.trials = []
        self.controller = self._build_controller()

    def _build_controller(self):
        """
        Builds the GRU Controller network for DDPG hyperparameter tuning.
        Input:  (batch_size, seq_len, 5) -> 4 normalized hyperparams + 1 validation score
        Output: (batch_size, 4) -> 4 normalized hyperparams in [0, 1]
        """
        tf.random.set_seed(self.seed)
        inputs = Input(shape=(self.history_seq_len, 5), name="ddpg_history_sequence")
        x = GRU(self.gru_units, return_sequences=False, name="ddpg_gru_controller")(inputs)
        x = Dense(32, activation="relu", name="ddpg_controller_dense")(x)
        outputs = Dense(4, activation="sigmoid", name="ddpg_proposed_hyperparams")(x)

        model = Model(inputs=inputs, outputs=outputs, name="DDPG_GRU_Tuning_Controller")
        model.compile(optimizer=Adam(learning_rate=0.01), loss="mse")
        return model

    def normalize_params(self, params):
        """Maps DDPG parameter dict to continuous [0, 1]^4 vector."""
        # 1. learning_rate: log-scale normalization
        log_lr = np.log(params["learning_rate"])
        log_min = np.log(self.param_bounds["learning_rate"][0])
        log_max = np.log(self.param_bounds["learning_rate"][1])
        u1 = (log_lr - log_min) / (log_max - log_min)

        # 2. batch_size: linear normalization
        bs_min, bs_max = self.param_bounds["batch_size"]
        u2 = (params["batch_size"] - bs_min) / (bs_max - bs_min)

        # 3. gamma: linear normalization
        g_min, g_max = self.param_bounds["gamma"]
        u3 = (params["gamma"] - g_min) / (g_max - g_min)

        # 4. tau: linear normalization
        t_min, t_max = self.param_bounds["tau"]
        u4 = (params["tau"] - t_min) / (t_max - t_min)

        return np.clip(np.array([u1, u2, u3, u4], dtype=np.float32), 0.0, 1.0)

    def denormalize_params(self, vec):
        """Maps continuous [0, 1]^4 vector back to real DDPG parameter bounds."""
        vec = np.clip(vec, 0.0, 1.0)

        # 1. learning_rate (log-scale)
        log_min = np.log(self.param_bounds["learning_rate"][0])
        log_max = np.log(self.param_bounds["learning_rate"][1])
        log_lr = log_min + vec[0] * (log_max - log_min)
        learning_rate = float(np.exp(log_lr))

        # 2. batch_size (integer)
        bs_min, bs_max = self.param_bounds["batch_size"]
        batch_size = int(np.round(bs_min + vec[1] * (bs_max - bs_min)))

        # 3. gamma (float)
        g_min, g_max = self.param_bounds["gamma"]
        gamma = float(np.round(g_min + vec[2] * (g_max - g_min), 4))

        # 4. tau (float)
        t_min, t_max = self.param_bounds["tau"]
        tau = float(np.round(t_min + vec[3] * (t_max - t_min), 5))

        return {
            "learning_rate": float(np.clip(learning_rate, self.param_bounds["learning_rate"][0], self.param_bounds["learning_rate"][1])),
            "batch_size": int(np.clip(batch_size, self.param_bounds["batch_size"][0], self.param_bounds["batch_size"][1])),
            "gamma": float(np.clip(gamma, self.param_bounds["gamma"][0], self.param_bounds["gamma"][1])),
            "tau": float(np.clip(tau, self.param_bounds["tau"][0], self.param_bounds["tau"][1])),
        }

    def record_trial(self, params, val_loss=0.0, val_acc=0.0, trial_type="Initial"):
        """Records an evaluated DDPG candidate and its validation performance."""
        norm_vec = self.normalize_params(params)
        score = float(val_acc)

        record = {
            "trial_id": len(self.trials) + 1,
            "params": params,
            "norm_vec": norm_vec.tolist(),
            "val_loss": float(val_loss) if val_loss is not None else 0.0,
            "val_acc": float(val_acc),
            "score": score,
            "trial_type": trial_type,
        }
        self.trials.append(record)
        return record

    def train_controller_on_history(self, epochs=25):
        """
        Trains the GRU controller on sequential sub-histories.
        Inputs:  sub-sequences of past trials.
        Targets: best observed DDPG hyperparameter configurations.
        """
        if len(self.trials) < 2:
            return 0.0

        X_train = []
        y_train = []

        observations = []
        for t in self.trials:
            feat = np.append(t["norm_vec"], t["score"])
            observations.append(feat)
        observations = np.array(observations, dtype=np.float32)

        scores = np.array([t["score"] for t in self.trials])

        for i in range(1, len(self.trials) + 1):
            sub_seq = observations[:i]
            if len(sub_seq) < self.history_seq_len:
                pad_len = self.history_seq_len - len(sub_seq)
                padding = np.tile(sub_seq[0], (pad_len, 1))
                seq = np.vstack([padding, sub_seq])
            else:
                seq = sub_seq[-self.history_seq_len:]

            sub_scores = scores[:i]
            sub_best_idx = np.argmax(sub_scores)
            target = self.trials[sub_best_idx]["norm_vec"]

            X_train.append(seq)
            y_train.append(target)

        X_train = np.array(X_train, dtype=np.float32)
        y_train = np.array(y_train, dtype=np.float32)

        history = self.controller.fit(X_train, y_train, epochs=epochs, verbose=0, batch_size=min(4, len(X_train)))
        final_loss = float(history.history["loss"][-1])
        return final_loss

    def propose_candidate(self, exploration_noise=0.08):
        """
        Uses the trained GRU controller to generate a new DDPG hyperparameter candidate
        conditioned on the complete history trajectory.
        """
        if len(self.trials) == 0:
            return {
                "learning_rate": 0.0003,
                "batch_size": 128,
                "gamma": 0.95,
                "tau": 0.005,
            }

        observations = []
        for t in self.trials:
            feat = np.append(t["norm_vec"], t["score"])
            observations.append(feat)
        observations = np.array(observations, dtype=np.float32)

        if len(observations) < self.history_seq_len:
            pad_len = self.history_seq_len - len(observations)
            padding = np.tile(observations[0], (pad_len, 1))
            current_seq = np.vstack([padding, observations])
        else:
            current_seq = observations[-self.history_seq_len:]

        current_seq = np.expand_dims(current_seq, axis=0)

        pred_vec = self.controller.predict(current_seq, verbose=0)[0]

        if exploration_noise > 0:
            noise = self.rng.normal(0, exploration_noise, size=pred_vec.shape)
            pred_vec = np.clip(pred_vec + noise, 0.0, 1.0)

        proposed_params = self.denormalize_params(pred_vec)
        return proposed_params

    def get_best_configuration(self):
        """Returns the trial with the highest validation score."""
        if not self.trials:
            return None, -1.0, None
        scores = [t["score"] for t in self.trials]
        best_idx = int(np.argmax(scores))
        best_trial = self.trials[best_idx]
        return best_trial["params"], best_trial["score"], best_trial

"""
run_model8_standalone.py - Standalone, Complete Implementation of Model 8: DDPG + GRU + EO.

Methodology & Architecture:
- Prediction Model: Strictly the official Model 3 DDPG baseline (MLPActor + MLPCritic).
- State dimension = 260 (tabular point-in-time scaled feature vector; zero sequential windows).
- ZERO GRU or recurrent modules exist inside Actor or Critic.
- Two-Stage External Metaheuristic Tuning:
    Stage 1: External GRU Meta-Learning Controller explores hyperparameter trajectories.
    Stage 2: External Equilibrium Optimizer (EO) refines the best GRU configuration locally.
    Final: One completely fresh DDPG model trained from scratch with optimal hyperparameters.
- Search Bounds:
    learning_rate: [0.0001, 0.001] (log scale)
    batch_size:    [64, 256] (integer)
    gamma:         [0.90, 0.999] (continuous float)
    tau:           [0.001, 0.01] (continuous float)
- Validation & Test Protocol:
    All tuning candidates are evaluated strictly on the full 10,000-row validation partition.
    Test set (rows 90,000:100,000) is strictly isolated until final single evaluation.
    Decision threshold is strictly fixed at tau = 0.50. Continuous action values used for ROC-AUC.
"""

import os
import sys
import gc
import time
import copy
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
)

# ---------------------------------------------------------------------
# 1. DDPG NETWORKS (STRICTLY MODEL 3 MLP — ZERO GRU IN PREDICTION)
# ---------------------------------------------------------------------

class MLPActor(nn.Module):
    """Deterministic policy network mapping feature vector (260,) to action in [0, 1]."""
    def __init__(self, state_dim=260, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, state):
        return self.net(state)


class MLPCritic(nn.Module):
    """Q-value network evaluating state-action pairs (state 260 + action 1 = 261)."""
    def __init__(self, state_dim=260, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.net(sa)


class ReplayBuffer:
    def __init__(self, capacity=40000, state_dim=260):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[idx], dtype=torch.float32),
            torch.as_tensor(self.actions[idx], dtype=torch.float32),
            torch.as_tensor(self.rewards[idx], dtype=torch.float32),
            torch.as_tensor(self.next_states[idx], dtype=torch.float32),
            torch.as_tensor(self.dones[idx], dtype=torch.float32),
        )


class DDPGAgent:
    def __init__(self, actor, critic, learning_rate=0.0003, gamma=0.95, tau=0.005, noise_std=0.152, device="cpu"):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.noise_std = noise_std

        self.actor = actor.to(device)
        self.actor_target = copy.deepcopy(actor).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)

        self.critic = critic.to(device)
        self.critic_target = copy.deepcopy(critic).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)

        self.criterion = nn.MSELoss()

    def select_action(self, state, noise=True):
        self.actor.eval()
        with torch.no_grad():
            s_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            if s_tensor.dim() == 1:
                s_tensor = s_tensor.unsqueeze(0)
            action = self.actor(s_tensor).cpu().numpy().ravel()
        self.actor.train()

        if noise:
            action = action + np.random.normal(0, self.noise_std, size=action.shape)
            action = np.clip(action, 0.0, 1.0)
        return action

    def update(self, replay_buffer, batch_size=128):
        states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_y = rewards + (1.0 - dones) * self.gamma * target_q

        current_q = self.critic(states, actions)
        critic_loss = self.criterion(current_q, target_y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        pred_actions = self.actor(states)
        actor_loss = -self.critic(states, pred_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        return float(critic_loss.item()), float(actor_loss.item())

    def predict_all(self, states, batch_size=512):
        self.actor.eval()
        actions = []
        with torch.no_grad():
            for i in range(0, len(states), batch_size):
                batch_s = torch.as_tensor(states[i:i + batch_size], dtype=torch.float32, device=self.device)
                batch_a = self.actor(batch_s).cpu().numpy().ravel()
                actions.append(batch_a)
        self.actor.train()
        return np.concatenate(actions)


def calculate_ddpg_reward(action, label):
    a_val = float(np.asarray(action).ravel()[0])
    l_val = float(np.asarray(label).ravel()[0])
    dist_penalty = 1.0 - 4.0 * ((a_val - l_val) ** 2)
    binary_pred = 1 if a_val >= 0.50 else 0
    step_bonus = 1.0 if binary_pred == int(l_val) else -1.0
    return float(dist_penalty + step_bonus)


def train_ddpg_loop(agent, X_train, y_train, timesteps=15000, batch_size=128, name="DDPG"):
    state_dim = X_train.shape[-1]
    buffer = ReplayBuffer(capacity=min(40000, len(X_train)), state_dim=state_dim)

    n_init = min(1000, len(X_train))
    init_indices = np.random.randint(0, len(X_train), size=n_init)
    for idx in init_indices:
        s = X_train[idx]
        y = y_train[idx]
        a = np.random.uniform(0.0, 1.0, size=(1,)).astype(np.float32)
        r = calculate_ddpg_reward(a, y)
        buffer.add(s, a, r, np.zeros_like(s), done=1.0)

    sample_indices = np.random.randint(0, len(X_train), size=timesteps)
    for step, idx in enumerate(sample_indices):
        s = X_train[idx]
        y = y_train[idx]
        a = agent.select_action(s, noise=True)
        r = calculate_ddpg_reward(a, y)
        buffer.add(s, a.reshape(1), r, np.zeros_like(s), done=1.0)

        if step % 2 == 0:
            agent.update(buffer, batch_size=batch_size)

    return agent


# ---------------------------------------------------------------------
# 2. EXTERNAL GRU CONTROLLER (STAGE 1 HYPERPARAMETER TUNER)
# ---------------------------------------------------------------------

class DDPGGRUHyperparameterTuner:
    """
    Recurrent GRU Meta-Optimizer that learns from hyperparameter trial trajectories
    to propose refined DDPG hyperparameter configurations.
    """
    def __init__(self, param_bounds=None, history_seq_len=3, gru_units=32, seed=42):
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
        tf.random.set_seed(self.seed)
        inputs = Input(shape=(self.history_seq_len, 5), name="ddpg_history_sequence")
        x = GRU(self.gru_units, return_sequences=False, name="ddpg_gru_controller")(inputs)
        x = Dense(32, activation="relu", name="ddpg_controller_dense")(x)
        outputs = Dense(4, activation="sigmoid", name="ddpg_proposed_hyperparams")(x)

        model = Model(inputs=inputs, outputs=outputs, name="DDPG_GRU_Tuning_Controller")
        model.compile(optimizer=Adam(learning_rate=0.01), loss="mse")
        return model

    def normalize_params(self, params):
        log_lr = np.log(params["learning_rate"])
        log_min = np.log(self.param_bounds["learning_rate"][0])
        log_max = np.log(self.param_bounds["learning_rate"][1])
        u1 = (log_lr - log_min) / (log_max - log_min)

        bs_min, bs_max = self.param_bounds["batch_size"]
        u2 = (params["batch_size"] - bs_min) / (bs_max - bs_min)

        g_min, g_max = self.param_bounds["gamma"]
        u3 = (params["gamma"] - g_min) / (g_max - g_min)

        t_min, t_max = self.param_bounds["tau"]
        u4 = (params["tau"] - t_min) / (t_max - t_min)

        return np.clip(np.array([u1, u2, u3, u4], dtype=np.float32), 0.0, 1.0)

    def denormalize_params(self, vec):
        vec = np.clip(vec, 0.0, 1.0)
        log_min = np.log(self.param_bounds["learning_rate"][0])
        log_max = np.log(self.param_bounds["learning_rate"][1])
        log_lr = log_min + vec[0] * (log_max - log_min)
        learning_rate = float(np.exp(log_lr))

        bs_min, bs_max = self.param_bounds["batch_size"]
        batch_size = int(np.round(bs_min + vec[1] * (bs_max - bs_min)))

        g_min, g_max = self.param_bounds["gamma"]
        gamma = float(np.round(g_min + vec[2] * (g_max - g_min), 4))

        t_min, t_max = self.param_bounds["tau"]
        tau = float(np.round(t_min + vec[3] * (t_max - t_min), 5))

        return {
            "learning_rate": float(np.clip(learning_rate, self.param_bounds["learning_rate"][0], self.param_bounds["learning_rate"][1])),
            "batch_size": int(np.clip(batch_size, self.param_bounds["batch_size"][0], self.param_bounds["batch_size"][1])),
            "gamma": float(np.clip(gamma, self.param_bounds["gamma"][0], self.param_bounds["gamma"][1])),
            "tau": float(np.clip(tau, self.param_bounds["tau"][0], self.param_bounds["tau"][1])),
        }

    def record_trial(self, params, val_loss=0.0, val_acc=0.0, trial_type="Initial"):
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
        if len(self.trials) < 2:
            return 0.0
        X_train, y_train = [], []
        observations = [np.append(t["norm_vec"], t["score"]) for t in self.trials]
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
        return float(history.history["loss"][-1])

    def propose_candidate(self, exploration_noise=0.08):
        if len(self.trials) == 0:
            return {"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005}

        observations = [np.append(t["norm_vec"], t["score"]) for t in self.trials]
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

        return self.denormalize_params(pred_vec)


# ---------------------------------------------------------------------
# 3. EXTERNAL EQUILIBRIUM OPTIMIZER (STAGE 2 HYPERPARAMETER REFINER)
# ---------------------------------------------------------------------

class EquilibriumOptimizer:
    """
    Equilibrium Optimizer (Faramarzi et al., 2020) for local hyperparameter refinement.
    """
    def __init__(self, eval_fn, param_bounds, param_types, pop_size=5, max_iter=2, a1=2.0, a2=1.0, GP=0.5, seed=42, maximize=True):
        self.eval_fn = eval_fn
        self.param_bounds = param_bounds
        self.param_types = param_types
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.a1 = a1
        self.a2 = a2
        self.GP = GP
        self.seed = seed
        self.maximize = maximize
        self.rng = np.random.default_rng(seed)

        self.param_names = list(param_bounds.keys())
        self.dim = len(self.param_names)
        self.lower_bounds = np.array([param_bounds[k][0] for k in self.param_names], dtype=np.float64)
        self.upper_bounds = np.array([param_bounds[k][1] for k in self.param_names], dtype=np.float64)
        self.all_evaluations = []

    def _decode_candidate(self, vec):
        params = {}
        for i, name in enumerate(self.param_names):
            val = float(vec[i])
            ptype = self.param_types[name]
            if ptype == "log_float":
                params[name] = float(np.exp(val))
            elif ptype is int:
                params[name] = int(np.round(val))
            else:
                params[name] = float(val)
        return params

    def _encode_candidate(self, params):
        vec = []
        for name in self.param_names:
            val = params[name]
            ptype = self.param_types[name]
            if ptype == "log_float":
                vec.append(np.log(val))
            else:
                vec.append(float(val))
        return np.array(vec, dtype=np.float64)

    def optimize(self, initial_candidate=None):
        pop = self.rng.uniform(self.lower_bounds, self.upper_bounds, size=(self.pop_size, self.dim))
        if initial_candidate is not None:
            pop[0] = self._encode_candidate(initial_candidate)

        fitness = np.zeros(self.pop_size)
        for i in range(self.pop_size):
            p = self._decode_candidate(pop[i])
            c_seed = self.seed + 1 + i
            fit = self.eval_fn(p, seed=c_seed)
            fitness[i] = fit
            self.all_evaluations.append({
                "iteration": 0, "candidate": i + 1, "seed": c_seed,
                "params": p, "fitness": fit, "preserved_elite": False
            })

        order = np.argsort(-fitness) if self.maximize else np.argsort(fitness)
        pop = pop[order]
        fitness = fitness[order]

        C_eq1 = pop[0].copy()
        C_eq2 = pop[min(1, self.pop_size - 1)].copy()
        C_eq3 = pop[min(2, self.pop_size - 1)].copy()
        C_eq4 = pop[min(3, self.pop_size - 1)].copy()
        fit_eq1 = fitness[0]
        history = [{"iteration": 0, "best_fitness": fit_eq1, "best_params": self._decode_candidate(C_eq1)}]

        for it in range(1, self.max_iter + 1):
            C_pool = np.vstack([C_eq1, C_eq2, C_eq3, C_eq4, (C_eq1 + C_eq2 + C_eq3 + C_eq4) / 4.0])
            t = (1.0 - (it / self.max_iter)) ** (self.a2 * (it / self.max_iter))

            new_pop = np.zeros_like(pop)
            new_pop[0] = C_eq1.copy()
            new_fitness = np.zeros(self.pop_size)
            new_fitness[0] = fit_eq1

            self.all_evaluations.append({
                "iteration": it, "candidate": 1, "seed": None,
                "params": self._decode_candidate(C_eq1), "fitness": fit_eq1, "preserved_elite": True
            })

            for i in range(1, self.pop_size):
                idx = self.rng.integers(0, 5)
                C_target = C_pool[idx]
                lambda_vec = self.rng.uniform(0, 1, size=self.dim)
                r_vec = self.rng.uniform(0, 1, size=self.dim)
                F_vec = self.a1 * np.sign(r_vec - 0.5) * (np.exp(-lambda_vec * t) - 1.0)
                GCP = 0.5 * self.rng.uniform(0, 1) * (1.0 if self.rng.uniform(0, 1) >= self.GP else 0.0)
                G0 = GCP * (C_target - lambda_vec * pop[i])
                G = G0 * F_vec
                C_new = C_target + (pop[i] - C_target) * F_vec + (G / (lambda_vec + 1e-10)) * (1.0 - F_vec)
                new_pop[i] = np.clip(C_new, self.lower_bounds, self.upper_bounds)

                p = self._decode_candidate(new_pop[i])
                c_seed = it * 100 + self.seed + 1 + i
                fit = self.eval_fn(p, seed=c_seed)
                new_fitness[i] = fit
                self.all_evaluations.append({
                    "iteration": it, "candidate": i + 1, "seed": c_seed,
                    "params": p, "fitness": fit, "preserved_elite": False
                })

            order = np.argsort(-new_fitness) if self.maximize else np.argsort(new_fitness)
            pop = new_pop[order]
            fitness = new_fitness[order]

            if (fitness[0] > fit_eq1) if self.maximize else (fitness[0] < fit_eq1):
                fit_eq1 = fitness[0]
                C_eq1 = pop[0].copy()
            C_eq2 = pop[min(1, self.pop_size - 1)].copy()
            C_eq3 = pop[min(2, self.pop_size - 1)].copy()
            C_eq4 = pop[min(3, self.pop_size - 1)].copy()

            history.append({"iteration": it, "best_fitness": fit_eq1, "best_params": self._decode_candidate(C_eq1)})

        return self._decode_candidate(C_eq1), fit_eq1, history


# ---------------------------------------------------------------------
# 4. DATA PIPELINE & EVALUATION
# ---------------------------------------------------------------------

def load_canonical_data(csv_path="data/processed/cleaned_dataset.csv"):
    if not os.path.exists(csv_path):
        alt = os.path.join("..", "..", csv_path)
        if os.path.exists(alt):
            csv_path = alt
        else:
            raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    X_df = df.drop(columns=["Label"])
    y = df["Label"].to_numpy(dtype=np.int32)

    X_train_raw = X_df.iloc[:80000].to_numpy(dtype=np.float32)
    y_train = y[:80000]
    X_val_raw = X_df.iloc[80000:90000].to_numpy(dtype=np.float32)
    y_val = y[80000:90000]
    X_test_raw = X_df.iloc[90000:].to_numpy(dtype=np.float32)
    y_test = y[90000:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    return {
        "X_train_scaled": X_train_scaled, "y_train": y_train,
        "X_val_scaled": X_val_scaled, "y_val": y_val,
        "X_test_scaled": X_test_scaled, "y_test": y_test,
    }


def evaluate_predictions(y_true, y_pred, y_prob, action_values=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (int(cm[0, 0]), 0, 0, 0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auc = roc_auc_score(y_true, y_prob)

    act_stats = {}
    if action_values is not None:
        act_stats = {
            "min": float(np.min(action_values)), "max": float(np.max(action_values)),
            "mean": float(np.mean(action_values)), "std": float(np.std(action_values)),
            "median": float(np.median(action_values)),
        }

    return {
        "Accuracy": float(acc), "Precision": float(prec), "Recall": float(rec),
        "F1 Score": float(f1), "Specificity": float(spec), "MCC": float(mcc),
        "ROC-AUC": float(auc), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Confusion Matrix": cm.tolist(), "Action Stats": act_stats,
    }


# ---------------------------------------------------------------------
# 5. MAIN RUNNER (TWO-STAGE EXTERNAL OPTIMIZATION)
# ---------------------------------------------------------------------

def main():
    print("=" * 85)
    print("MODEL 8: DDPG + GRU + EO (STANDALONE RUNNER)")
    print("=" * 85)
    start_time = time.time()

    data = load_canonical_data()
    STAGE1_SEED_BASE = 8100
    EO_SEED_BASE = 8200
    FINAL_SEED = 8008

    # -----------------------------------------------------------------
    # STAGE 1: GRU META-LEARNING HYPERPARAMETER TUNING
    # -----------------------------------------------------------------
    print("\n[STAGE 1: GRU TUNING] Evaluating 12 candidates (4,000 steps each)...")
    tuner = DDPGGRUHyperparameterTuner(seed=FINAL_SEED)

    initial_candidates = [
        {"learning_rate": 0.00030, "batch_size": 128, "gamma": 0.950, "tau": 0.0050},  # 1. Baseline
        {"learning_rate": 0.00010, "batch_size": 64,  "gamma": 0.900, "tau": 0.0010},  # 2. Low LR / small batch
        {"learning_rate": 0.00100, "batch_size": 256, "gamma": 0.999, "tau": 0.0100},  # 3. High LR / large batch
        {"learning_rate": 0.00015, "batch_size": 192, "gamma": 0.920, "tau": 0.0030},  # 4. Low gamma
        {"learning_rate": 0.00060, "batch_size": 96,  "gamma": 0.975, "tau": 0.0070},  # 5. High gamma
        {"learning_rate": 0.00045, "batch_size": 224, "gamma": 0.940, "tau": 0.0090},  # 6. Balanced broad
    ]

    for idx, params in enumerate(initial_candidates, start=1):
        cand_seed = STAGE1_SEED_BASE + idx
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)

        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(cand_actor, cand_critic, learning_rate=params["learning_rate"], gamma=params["gamma"], tau=params["tau"])

        train_ddpg_loop(cand_agent, data["X_train_scaled"], data["y_train"], timesteps=4000, batch_size=params["batch_size"], name=f"Stage1-Init-{idx}")
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(params, val_acc=val_acc, trial_type="Initial")
        print(f"  [Stage 1 Cand {idx:2d}/12] Val Acc: {val_acc:.4f} | {params}")

        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()

    for it in range(1, 7):
        tuner.train_controller_on_history(epochs=25)
        exploration_noise = max(0.04, 0.10 / (1 + 0.15 * it))
        proposed_params = tuner.propose_candidate(exploration_noise=exploration_noise)

        trial_id = len(initial_candidates) + it
        cand_seed = STAGE1_SEED_BASE + trial_id
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)

        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(cand_actor, cand_critic, learning_rate=proposed_params["learning_rate"], gamma=proposed_params["gamma"], tau=proposed_params["tau"])

        train_ddpg_loop(cand_agent, data["X_train_scaled"], data["y_train"], timesteps=4000, batch_size=proposed_params["batch_size"], name=f"Stage1-GRU-{it}")
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(proposed_params, val_acc=val_acc, trial_type="GRU-Guided")
        print(f"  [Stage 1 Cand {trial_id:2d}/12] Val Acc: {val_acc:.4f} | {proposed_params}")

        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()

    best_gru_trial = max(tuner.trials, key=lambda t: t["score"])
    best_gru_params = best_gru_trial["params"]
    best_gru_fitness = best_gru_trial["score"]
    print(f"\n[STAGE 1 RESULT] Best GRU Candidate: Trial {best_gru_trial['trial_id']} ({best_gru_trial['trial_type']})")
    print(f"  Parameters: {best_gru_params} (Val Accuracy: {best_gru_fitness:.4f})")

    # -----------------------------------------------------------------
    # STAGE 2: EQUILIBRIUM OPTIMIZER (EO) HYPERPARAMETER REFINEMENT
    # -----------------------------------------------------------------
    print("\n[STAGE 2: EO REFINEMENT] Refining best GRU candidate with Equilibrium Optimizer...")

    eo_param_bounds = {
        "learning_rate": (float(np.log(0.0001)), float(np.log(0.001))),
        "gamma": (0.90, 0.999),
        "tau": (0.001, 0.01),
        "batch_size": (64, 256),
    }
    eo_param_types = {
        "learning_rate": "log_float",
        "gamma": float,
        "tau": float,
        "batch_size": int,
    }

    def eval_eo_candidate(params, seed=8200):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        c_actor = MLPActor(state_dim=260, hidden_dim=256)
        c_critic = MLPCritic(state_dim=260, hidden_dim=256)
        c_agent = DDPGAgent(c_actor, c_critic, learning_rate=params["learning_rate"], gamma=params["gamma"], tau=params["tau"])

        train_ddpg_loop(c_agent, data["X_train_scaled"], data["y_train"], timesteps=4000, batch_size=params["batch_size"], name="Stage2-EO-Cand")
        val_actions = c_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        fit = float((val_preds == data["y_val"]).mean())

        del c_agent, c_actor, c_critic, val_actions, val_preds
        gc.collect()
        return fit

    eo = EquilibriumOptimizer(
        eval_fn=eval_eo_candidate,
        param_bounds=eo_param_bounds,
        param_types=eo_param_types,
        pop_size=5,
        max_iter=2,
        seed=EO_SEED_BASE,
        maximize=True,
    )

    init_cand_eo = {
        "learning_rate": float(np.log(best_gru_params["learning_rate"])),
        "gamma": float(best_gru_params["gamma"]),
        "tau": float(best_gru_params["tau"]),
        "batch_size": int(best_gru_params["batch_size"]),
    }
    best_eo_params, best_eo_fitness, eo_history = eo.optimize(initial_candidate=init_cand_eo)

    print(f"\n[STAGE 2 RESULT] EO Refinement Complete:")
    print(f"  Refined Parameters: {best_eo_params}")
    print(f"  Validation Fitness : {best_eo_fitness:.4f}")

    # -----------------------------------------------------------------
    # FINAL MODEL 8 TRAINING (1 completely fresh DDPG model, 15,000 steps)
    # -----------------------------------------------------------------
    print(f"\n[FINAL TRAINING] Training fresh Model 8 with FINAL_SEED = {FINAL_SEED} for 15,000 steps...")
    random.seed(FINAL_SEED)
    np.random.seed(FINAL_SEED)
    torch.manual_seed(FINAL_SEED)

    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(final_actor, final_critic, learning_rate=best_eo_params["learning_rate"], gamma=best_eo_params["gamma"], tau=best_eo_params["tau"])

    train_ddpg_loop(final_agent, data["X_train_scaled"], data["y_train"], timesteps=15000, batch_size=best_eo_params["batch_size"], name="Final-Model8")
    train_duration = (time.time() - start_time) / 60
    print(f"Final Model 8 training complete. Total elapsed time: {train_duration:.2f} min")

    # -----------------------------------------------------------------
    # FINAL TEST (Evaluated once on untouched test set at threshold 0.50)
    # -----------------------------------------------------------------
    print("\n[FINAL TEST] Evaluating untouched test set (10,000 samples at threshold 0.50)...")
    test_actions = final_agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)

    metrics = evaluate_predictions(data["y_test"], test_preds, y_prob=test_actions, action_values=test_actions)

    print("\n" + "=" * 85)
    print("MODEL 8: DDPG + GRU + EO OFFICIAL BENCHMARK RESULTS")
    print("=" * 85)
    print(f"Accuracy    : {metrics['Accuracy']:.4f}")
    print(f"Precision   : {metrics['Precision']:.4f}")
    print(f"Recall      : {metrics['Recall']:.4f}")
    print(f"F1 Score    : {metrics['F1 Score']:.4f}")
    print(f"Specificity : {metrics['Specificity']:.4f}")
    print(f"MCC         : {metrics['MCC']:.4f}")
    print(f"ROC-AUC     : {metrics['ROC-AUC']:.4f}")
    print(f"Confusion Matrix: TN={metrics['TN']}, FP={metrics['FP']}, FN={metrics['FN']}, TP={metrics['TP']}")
    print(f"Action Stats    : {metrics['Action Stats']}")
    print("=" * 85)

    # Save dedicated files
    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    torch.save(final_agent.actor.state_dict(), "models/08_ddpg_gru_eo_actor.pt")
    torch.save(final_agent.critic.state_dict(), "models/08_ddpg_gru_eo_critic.pt")
    print("  [SAVED] models/08_ddpg_gru_eo_actor.pt and models/08_ddpg_gru_eo_critic.pt")

    params_path = "output/08_ddpg_gru_eo_params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_hyperparameters": best_eo_params,
            "validation_fitness": float(best_eo_fitness),
            "locked_threshold": 0.50,
            "final_seed": FINAL_SEED,
            "stage1_seed_base": STAGE1_SEED_BASE,
            "eo_seed_base": EO_SEED_BASE,
            "stage1_best_gru_candidate": best_gru_trial,
            "stage1_gru_history": tuner.trials,
            "stage2_eo_history": eo_history,
            "stage2_eo_evaluations": eo.all_evaluations,
        }, f, indent=2)
    print(f"  [SAVED] {params_path}")

    results_path = "output/08_ddpg_gru_eo_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "Model": "DDPG + GRU + EO",
            "Accuracy": metrics["Accuracy"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
            "F1 Score": metrics["F1 Score"],
            "Specificity": metrics["Specificity"],
            "MCC": metrics["MCC"],
            "ROC-AUC": metrics["ROC-AUC"],
            "TN": metrics["TN"],
            "FP": metrics["FP"],
            "FN": metrics["FN"],
            "TP": metrics["TP"],
            "Confusion Matrix": metrics["Confusion Matrix"],
            "Action Stats": metrics["Action Stats"],
            "training_time_min": round(train_duration, 2),
            "best_hyperparameters": best_eo_params,
            "validation_fitness": float(best_eo_fitness),
            "final_seed": FINAL_SEED,
            "locked_threshold": 0.50,
        }, f, indent=2)
    print(f"  [SAVED] {results_path}")


if __name__ == "__main__":
    main()

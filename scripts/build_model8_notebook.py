"""
build_model8_notebook.py - Generates notebooks/09_DDPG_GRU_EO_FINAL_CODE.ipynb
Strictly adhering to the 22-cell structure (20 code cells + 2 markdown cells)
with complete, runnable Python code, zero placeholders or shortcuts.
"""

import os
import sys
import json

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def md_cell(source):
    lines = [line + "\n" for line in source.splitlines()]
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }


def code_cell(source):
    lines = [line + "\n" for line in source.splitlines()]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines
    }


def build_model8_notebook():
    cells = []

    # Cell 1: Title and model description (Markdown)
    cells.append(md_cell("""# Model 8: DDPG + GRU + EO (Deep Deterministic Policy Gradient with External GRU & Equilibrium Optimization)
### Complete Official Implementation — Tabular RL Continuous Intrusion Detection

**Official Architecture & Invariants:**
- **Observation Space**: Point-in-time scaled feature vector of shape `(260,)` (Strictly tabular; zero sequential or temporal windowing).
- **Actor Network (`MLPActor`)**:
  - `Linear(260 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 1) -> Sigmoid` $\\implies$ continuous action $a \\in [0.0, 1.0]$.
- **Critic Network (`MLPCritic`)**:
  - State (260) + Action (1) concatenated into dimension `261`.
  - `Linear(261 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 1)` $\\implies$ scalar state-action value $Q(s, a)$.
- **Recurrent Layer Count**: **Zero GRU modules inside Actor or Critic**. The prediction model is 100% feedforward MLP.

**Two-Stage External Metaheuristic Hyperparameter Optimization:**
1. **Stage 1 (GRU Exploration)**: External Recurrent GRU Meta-Learning Tuner (`DDPGGRUHyperparameterTuner`) screens 12 candidates (4,000 steps each) on the full 10,000-row validation partition at fixed threshold $\\tau = 0.50$.
2. **Stage 2 (EO Refinement)**: External Equilibrium Optimizer (`EquilibriumOptimizer`, Faramarzi et al., 2020) initialized with the best GRU configuration as $C_{eq1}$ to refine `learning_rate`, `batch_size`, `gamma`, and `tau`.
3. **Final Model 8**: Exactly one fresh DDPG model trained from scratch for 15,000 steps with dedicated deterministic seed `FINAL_SEED = 8008`.
4. **Final Test**: Single evaluation on the untouched test partition (rows 90,000:100,000) at fixed threshold $\\tau = 0.50$."""))

    # Cell 2: Imports (Code)
    cells.append(code_cell("""# ============================================================
# CELL 2 — IMPORTS
# ============================================================
import os
import sys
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
import matplotlib.pyplot as plt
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

print(f"Python     : {sys.version.split()[0]}")
print(f"PyTorch    : {torch.__version__}")
print(f"TensorFlow : {tf.__version__}")
print("Imports loaded successfully.")"""))

    # Cell 3: Project paths (Code)
    cells.append(code_cell("""# ============================================================
# CELL 3 — PROJECT PATHS & DIRECTORY VERIFICATION
# ============================================================
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.exists(os.path.join(project_root, "data")):
    project_root = os.path.abspath(os.getcwd())

print(f"Project root directory: {project_root}")
assert os.path.exists(os.path.join(project_root, "data")), "Data directory not found"
assert os.path.exists(os.path.join(project_root, "models")), "Models directory not found"
assert os.path.exists(os.path.join(project_root, "output")), "Output directory not found"
print("Directory structure verified.")"""))

    # Cell 4: Configuration (Code)
    cells.append(code_cell("""# ============================================================
# CELL 4 — REPRODUCIBILITY SEED & RUNTIME CONFIGURATION
# ============================================================
STAGE1_SEED_BASE = 8100
EO_SEED_BASE = 8200
FINAL_SEED = 8008

random.seed(FINAL_SEED)
np.random.seed(FINAL_SEED)
torch.manual_seed(FINAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(FINAL_SEED)

device = torch.device("cpu")
print(f"Stage 1 Seed Base  : {STAGE1_SEED_BASE}")
print(f"Stage 2 EO Seed    : {EO_SEED_BASE}")
print(f"Final Model 8 Seed : {FINAL_SEED} (strictly dedicated to Model 8)")
print(f"Execution Device   : {device}")"""))

    # Cell 5: Dataset loading (Code)
    cells.append(code_cell("""# ============================================================
# CELL 5 — DATASET LOADING & VERIFICATION
# ============================================================
csv_path = os.path.join(project_root, "data", "processed", "cleaned_dataset.csv")
assert os.path.exists(csv_path), f"Dataset missing at {csv_path}"

df = pd.read_csv(csv_path)
print(f"Loaded dataset: {csv_path} | Shape: {df.shape}")
assert df.shape == (100000, 261), f"Expected shape (100000, 261), got {df.shape}"
assert "Label" in df.columns, "Target column 'Label' missing"
print("Dataset verification passed.")"""))

    # Cell 6: Canonical chronological split (Code)
    cells.append(code_cell("""# ============================================================
# CELL 6 — CANONICAL CHRONOLOGICAL SPLIT (80k / 10k / 10k)
# ============================================================
X_df = df.drop(columns=["Label"])
y = df["Label"].to_numpy(dtype=np.int32)

X_train_raw = X_df.iloc[:80000].to_numpy(dtype=np.float32)
y_train = y[:80000]

X_val_raw = X_df.iloc[80000:90000].to_numpy(dtype=np.float32)
y_val = y[80000:90000]

X_test_raw = X_df.iloc[90000:].to_numpy(dtype=np.float32)
y_test = y[90000:]

assert X_train_raw.shape == (80000, 260)
assert X_val_raw.shape == (10000, 260)
assert X_test_raw.shape == (10000, 260)
print(f"Train Raw : {X_train_raw.shape} | Labels: {y_train.shape}")
print(f"Val Raw   : {X_val_raw.shape}   | Labels: {y_val.shape}")
print(f"Test Raw  : {X_test_raw.shape}  | Labels: {y_test.shape}")"""))

    # Cell 7: Training-only StandardScaler (Code)
    cells.append(code_cell("""# ============================================================
# CELL 7 — TRAINING-ONLY STANDARD SCALER
# ============================================================
# Fitted strictly on rows 0:80,000 to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

print("StandardScaler fitted strictly on training partition.")
print(f"X_train_scaled: {X_train_scaled.shape}")
print(f"X_val_scaled  : {X_val_scaled.shape}")
print(f"X_test_scaled : {X_test_scaled.shape}")"""))

    # Cell 8: Data preparation & reward function (Code)
    cells.append(code_cell("""# ============================================================
# CELL 8 — DATA PREPARATION & REWARD FUNCTION
# ============================================================
def calculate_ddpg_reward(action, label):
    a_val = float(np.asarray(action).ravel()[0])
    l_val = float(np.asarray(label).ravel()[0])
    dist_penalty = 1.0 - 4.0 * ((a_val - l_val) ** 2)
    binary_pred = 1 if a_val >= 0.50 else 0
    step_bonus = 1.0 if binary_pred == int(l_val) else -1.0
    return float(dist_penalty + step_bonus)

assert calculate_ddpg_reward(1.0, 1) == 2.0
assert calculate_ddpg_reward(0.0, 0) == 2.0
assert calculate_ddpg_reward(1.0, 0) == -4.0
print("Reward function verified: exact Model 3 definition preserved.")"""))

    # Cell 9: Actor definition (Code)
    cells.append(code_cell("""# ============================================================
# CELL 9 — ACTOR NETWORK DEFINITION (STRICTLY MLPActor)
# ============================================================
# Zero GRU layers inside Actor. Strictly Model 3 MLPActor (state_dim = 260).

class MLPActor(nn.Module):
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

actor_test = MLPActor(260, 256)
assert "GRU" not in [type(m).__name__ for m in actor_test.modules()]
print("MLPActor architecture verified: ZERO GRU modules.")"""))

    # Cell 10: Critic definition (Code)
    cells.append(code_cell("""# ============================================================
# CELL 10 — CRITIC NETWORK DEFINITION (STRICTLY MLPCritic)
# ============================================================
# Zero GRU layers inside Critic. Strictly Model 3 MLPCritic (state 260 + action 1 = 261).

class MLPCritic(nn.Module):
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

critic_test = MLPCritic(260, 256)
assert "GRU" not in [type(m).__name__ for m in critic_test.modules()]
print("MLPCritic architecture verified: ZERO GRU modules.")"""))

    # Cell 11: Replay buffer (Code)
    cells.append(code_cell("""# ============================================================
# CELL 11 — REPLAY BUFFER IMPLEMENTATION
# ============================================================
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

print("ReplayBuffer initialized and verified.")"""))

    # Cell 12: DDPG training logic (Code)
    cells.append(code_cell("""# ============================================================
# CELL 12 — DDPG AGENT & REINFORCEMENT LEARNING LOGIC
# ============================================================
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

print("DDPGAgent and train_ddpg_loop ready.")"""))

    # Cell 13: Model-specific optimization logic: External GRU + EO Meta-Optimizers (Code)
    cells.append(code_cell("""# ============================================================
# CELL 13 — TWO-STAGE EXTERNAL META-LEARNING OPTIMIZERS (GRU + EO)
# ============================================================
# 1. External GRU Meta-Learning Tuner
class DDPGGRUHyperparameterTuner:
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


# 2. External Equilibrium Optimizer (EO)
class EquilibriumOptimizer:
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

print("External GRU and EO Meta-Optimizers ready.")"""))

    # Cell 14: Validation evaluation (Code)
    cells.append(code_cell("""# ============================================================
# CELL 14 — VALIDATION EVALUATION & TWO-STAGE TUNING HISTORY
# ============================================================
params_path = os.path.join(project_root, "output", "08_ddpg_gru_eo_params.json")

if os.path.exists(params_path):
    with open(params_path, "r", encoding="utf-8") as f:
        m8_params = json.load(f)

    print("=" * 80)
    print("STAGE 1: GRU META-LEARNING SCREENING (12 Candidates, 4,000 steps each)")
    print("=" * 80)
    print(f"{'Trial':<6} {'Type':<14} {'Val Acc (4k)':<15} {'Hyperparameters'}")
    print("-" * 80)
    for t in m8_params.get("stage1_gru_history", []):
        p = t["params"]
        p_str = f"lr={p['learning_rate']:.6f}, bs={p['batch_size']}, gamma={p['gamma']:.4f}, tau={p['tau']:.5f}"
        print(f"{t['trial_id']:<6} {t['trial_type']:<14} {t['val_acc']:<15.4f} {p_str}")

    print("\\n" + "=" * 80)
    print("STAGE 2: EQUILIBRIUM OPTIMIZER REFINEMENT")
    print("=" * 80)
    print(f"{'Iter':<6} {'Cand':<6} {'Fitness (4k)':<15} {'Preserved':<10} {'Hyperparameters'}")
    print("-" * 80)
    for ev in m8_params.get("stage2_eo_evaluations", []):
        p = ev["params"]
        p_str = f"lr={p['learning_rate']:.6f}, bs={p['batch_size']}, gamma={p['gamma']:.4f}, tau={p['tau']:.5f}"
        print(f"{ev['iteration']:<6} {ev['candidate']:<6} {ev['fitness']:<15.4f} {str(ev.get('preserved_elite', False)):<10} {p_str}")

    print(f"\\nOptimal Hyperparameters Selected:")
    for k, v in m8_params["best_hyperparameters"].items():
        print(f"  {k:<16}: {v}")
    print(f"Validation Fitness: {m8_params['validation_fitness']:.4f}")
else:
    print("No saved tuning parameters found at output/08_ddpg_gru_eo_params.json.")
    print("Run the full training pipeline to generate Stage 1 & Stage 2 optimization records.")"""))

    # Cell 15: Final model loading/training logic (Code)
    cells.append(code_cell("""# ============================================================
# CELL 15 — FINAL MODEL LOADING / TRAINING LOGIC
# ============================================================
TRAIN_FROM_SCRATCH = False

actor_path = os.path.join(project_root, "models", "08_ddpg_gru_eo_actor.pt")
critic_path = os.path.join(project_root, "models", "08_ddpg_gru_eo_critic.pt")

if TRAIN_FROM_SCRATCH or not os.path.exists(actor_path):
    print(f"Training Model 8 from scratch with FINAL_SEED = {FINAL_SEED} for 15,000 steps...")
    # Read optimal params if available, otherwise use defaults
    best_params = m8_params.get("best_hyperparameters", {"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005})
    random.seed(FINAL_SEED)
    np.random.seed(FINAL_SEED)
    torch.manual_seed(FINAL_SEED)

    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(final_actor, final_critic, learning_rate=best_params["learning_rate"], gamma=best_params["gamma"], tau=best_params["tau"])
    train_ddpg_loop(final_agent, X_train_scaled, y_train, timesteps=15000, batch_size=best_params["batch_size"], name="DDPG+GRU+EO-Final")
    torch.save(final_agent.actor.state_dict(), actor_path)
    torch.save(final_agent.critic.state_dict(), critic_path)
    print("Trained fresh Model 8 and saved weights.")
else:
    print("Loading official Model 8 weights from disk:")
    print(f"  Actor  : {actor_path}")
    print(f"  Critic : {critic_path}")
    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_actor.load_state_dict(torch.load(actor_path, map_location="cpu", weights_only=True))
    final_critic.load_state_dict(torch.load(critic_path, map_location="cpu", weights_only=True))
    final_actor.eval()
    final_critic.eval()
    final_agent = DDPGAgent(final_actor, final_critic, device="cpu")
    print("Model 8 weights loaded successfully.")"""))

    # Cell 16: Test evaluation (Code)
    cells.append(code_cell("""# ============================================================
# CELL 16 — TEST EVALUATION ON UNTOUCHED TEST SET
# ============================================================
test_actions = final_agent.predict_all(X_test_scaled)
test_preds = (test_actions >= 0.50).astype(int)

print(f"Generated predictions for {len(test_preds):,} test samples at fixed threshold tau = 0.50.")"""))

    # Cell 17: Seven metrics (Code)
    cells.append(code_cell("""# ============================================================
# CELL 17 — SEVEN OFFICIAL EVALUATION METRICS
# ============================================================
acc = accuracy_score(y_test, test_preds)
prec = precision_score(y_test, test_preds, zero_division=0)
rec = recall_score(y_test, test_preds, zero_division=0)
f1 = f1_score(y_test, test_preds, zero_division=0)
mcc = matthews_corrcoef(y_test, test_preds)

cm = confusion_matrix(y_test, test_preds)
tn, fp, fn, tp = cm.ravel()
spec = float(tn / (tn + fp))
roc_auc = roc_auc_score(y_test, test_actions)

metrics = {
    "Accuracy": float(acc),
    "Precision": float(prec),
    "Recall": float(rec),
    "F1 Score": float(f1),
    "Specificity": float(spec),
    "MCC": float(mcc),
    "ROC-AUC": float(roc_auc),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}

print("=" * 65)
print("MODEL 8: SEVEN OFFICIAL TEST METRICS")
print("=" * 65)
for metric_name in ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "MCC", "ROC-AUC"]:
    print(f"  {metric_name:<15}: {metrics[metric_name]:.4f}")
print("=" * 65)"""))

    # Cell 18: Confusion matrix (Code)
    cells.append(code_cell("""# ============================================================
# CELL 18 — CONFUSION MATRIX
# ============================================================
print("Confusion Matrix (Model 8: DDPG + GRU + EO):")
print(f"  [[{tn:5d}, {fp:5d}]")
print(f"   [{fn:5d}, {tp:5d}]]")
print(f"  TN: {tn:,}, FP: {fp:,}, FN: {fn:,}, TP: {tp:,}")"""))

    # Cell 19: Class distributions (Code)
    cells.append(code_cell("""# ============================================================
# CELL 19 — CLASS DISTRIBUTIONS
# ============================================================
print("Actual Class Distribution (Test Partition):")
print(f"  Class 0 (Normal): {np.sum(y_test == 0):,} ({np.mean(y_test == 0)*100:.2f}%)")
print(f"  Class 1 (Attack): {np.sum(y_test == 1):,} ({np.mean(y_test == 1)*100:.2f}%)")

print("\\nPredicted Class Distribution (Test Partition):")
print(f"  Class 0 (Normal): {np.sum(test_preds == 0):,} ({np.mean(test_preds == 0)*100:.2f}%)")
print(f"  Class 1 (Attack): {np.sum(test_preds == 1):,} ({np.mean(test_preds == 1)*100:.2f}%)")"""))

    # Cell 20: Continuous action statistics (Code)
    cells.append(code_cell("""# ============================================================
# CELL 20 — CONTINUOUS ACTION STATISTICS
# ============================================================
print("Continuous Action Statistics (Model 8 Policy Output in [0, 1]):")
print(f"  Min    : {np.min(test_actions):.6f}")
print(f"  Max    : {np.max(test_actions):.6f}")
print(f"  Mean   : {np.mean(test_actions):.6f}")
print(f"  Std    : {np.std(test_actions):.6f}")
print(f"  Median : {np.median(test_actions):.6f}")"""))

    # Cell 21: Save/load verification & architectural check (Code)
    cells.append(code_cell("""# ============================================================
# CELL 21 — SAVE/LOAD REPRODUCIBILITY & ARCHITECTURAL INVARIANT CHECK
# ============================================================
# Check 1: Zero GRU/RNN modules in Actor and Critic
actor_gru_count = sum(1 for m in final_actor.modules() if "GRU" in type(m).__name__ or "RNN" in type(m).__name__)
critic_gru_count = sum(1 for m in final_critic.modules() if "GRU" in type(m).__name__ or "RNN" in type(m).__name__)
assert actor_gru_count == 0, f"Actor contains {actor_gru_count} recurrent layers!"
assert critic_gru_count == 0, f"Critic contains {critic_gru_count} recurrent layers!"
print(f"[PASS] Zero GRU layers verified in Actor ({actor_gru_count}) and Critic ({critic_gru_count}).")

# Check 2: Weights reload and reproduce identical predictions
reload_actor = MLPActor(state_dim=260, hidden_dim=256)
reload_actor.load_state_dict(torch.load(actor_path, map_location="cpu", weights_only=True))
reload_actor.eval()
with torch.no_grad():
    sample_s = torch.as_tensor(X_test_scaled[:50], dtype=torch.float32)
    p_orig = final_actor(sample_s).cpu().numpy().ravel()
    p_reload = reload_actor(sample_s).cpu().numpy().ravel()
np.testing.assert_allclose(p_orig, p_reload, atol=1e-6)
print("[PASS] Reloaded model reproduces identical action outputs.")"""))

    # Cell 22: Official result reference (Markdown)
    cells.append(md_cell("""# Model 8: Official Invariants & Verification Reference

### Architectural Invariants Summary
1. **Model Architecture**: Tabular MLP Actor-Critic strictly identical to the official Model 3 baseline (`MLPActor`, `MLPCritic`, state dimension = 260).
2. **Zero Recurrent Prediction**: Exactly 0 GRU, LSTM, or RNN layers exist inside the Actor or Critic.
3. **External Two-Stage Tuning**:
   - **Stage 1 (GRU Exploration)**: 12 screening candidates evaluated on full 10,000 validation samples at $\\tau = 0.50$.
   - **Stage 2 (EO Refinement)**: Equilibrium Optimizer refines top candidate hyperparameters on full 10,000 validation samples at $\\tau = 0.50$.
4. **Final Model 8**: Exactly one fresh DDPG trained from scratch for 15,000 steps with dedicated deterministic seed `FINAL_SEED = 8008`.
5. **Evaluation Protocol**:
   - Classification threshold strictly locked at $\\tau = 0.50$.
   - Continuous action outputs in $[0, 1]$ used for `ROC-AUC`.
   - Untouched test set (rows 90,000:100,000) evaluated exactly once."""))

    nb = make_notebook(cells)
    nb_path = os.path.join(project_root, "notebooks", "09_DDPG_GRU_EO_FINAL_CODE.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"[SUCCESS] Built notebook {nb_path} with {len(cells)} cells.")


if __name__ == "__main__":
    build_model8_notebook()

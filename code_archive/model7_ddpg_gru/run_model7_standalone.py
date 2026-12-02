"""
run_model7_standalone.py - Standalone, Complete Implementation of Model 7: DDPG + GRU (Corrected Two-Stage Budget).

Methodology & Architecture:
- The classification model is strictly the official Model 3 DDPG baseline (MLPActor + MLPCritic).
- State dimension = 260 (tabular point-in-time scaled feature vector).
- GRU is ONLY an external hyperparameter optimizer (tuner). Zero GRU layers inside Actor or Critic.
- Search bounds:
    learning_rate: [0.0001, 0.001] (log scale)
    batch_size:    [64, 256] (integer)
    gamma:         [0.90, 0.999] (float)
    tau:           [0.001, 0.01] (float)

Two-Stage Tuning Budget Correction:
- Stage 1 (Screening):
    12 candidates (6 initial diverse + 6 GRU-guided)
    Trained for 4,000 steps each with deterministic seeds (7101-7112)
    Evaluated on full 10,000 validation samples at threshold 0.50
- Stage 2 (Full-Budget Re-Evaluation):
    Top 3 Stage-1 candidates PLUS baseline (lr=0.0003, bs=128, gamma=0.95, tau=0.005) = exactly 4 configurations
    Trained from scratch for 15,000 steps each with STAGE2_SEED = 7200
    Evaluated on full 10,000 validation samples at threshold 0.50
- Final Selection:
    Configuration with highest 15,000-step validation accuracy from Stage 2
- Final Model 7 Training:
    1 completely fresh DDPG model trained from scratch for 15,000 steps using FINAL_SEED = 7007
- Final Test:
    Single evaluation on untouched 10,000 test samples at threshold 0.50
    Continuous action values used for ROC-AUC
"""

import os
import sys
import gc
import time
import copy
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
# 1. DDPG NETWORKS (STRICTLY MODEL 3 MLP - ZERO GRU IN PREDICTION)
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
# 2. GRU CONTROLLER (HYPERPARAMETER TUNER)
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
        return float(history.history["loss"][-1])

    def propose_candidate(self, exploration_noise=0.08):
        if len(self.trials) == 0:
            return {"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005}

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

        return self.denormalize_params(pred_vec)


# ---------------------------------------------------------------------
# 3. DATA & EVALUATION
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
# 4. MAIN RUNNER (TWO-STAGE METHODOLOGICAL CORRECTION)
# ---------------------------------------------------------------------

def main():
    print("=" * 85)
    print("MODEL 7: DDPG + GRU (CORRECTED TWO-STAGE TUNING BUDGET)")
    print("=" * 85)

    data = load_canonical_data()
    STAGE2_SEED = 7200
    FINAL_SEED = 7007
    candidate_seed_base = 7100

    # -----------------------------------------------------------------
    # STAGE 1: CANDIDATE SCREENING (12 candidates, 4,000 steps each)
    # -----------------------------------------------------------------
    print("\n[STAGE 1: SCREENING] Evaluating 12 candidates for 4,000 steps each...")
    tuner = DDPGGRUHyperparameterTuner(seed=FINAL_SEED)

    initial_candidates = [
        {"learning_rate": 0.00030, "batch_size": 128, "gamma": 0.950, "tau": 0.0050},  # 1. Baseline reference
        {"learning_rate": 0.00010, "batch_size": 64,  "gamma": 0.900, "tau": 0.0010},  # 2. Conservative / small batch
        {"learning_rate": 0.00100, "batch_size": 256, "gamma": 0.999, "tau": 0.0100},  # 3. High capacity / large batch
        {"learning_rate": 0.00015, "batch_size": 192, "gamma": 0.920, "tau": 0.0030},  # 4. Moderate discount
        {"learning_rate": 0.00060, "batch_size": 96,  "gamma": 0.975, "tau": 0.0070},  # 5. Higher LR & tau
        {"learning_rate": 0.00045, "batch_size": 224, "gamma": 0.940, "tau": 0.0090},  # 6. Balanced broad
    ]

    # Evaluate 6 initial candidates
    for idx, params in enumerate(initial_candidates, start=1):
        cand_seed = candidate_seed_base + idx
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)

        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(cand_actor, cand_critic, learning_rate=params["learning_rate"], gamma=params["gamma"], tau=params["tau"])

        train_ddpg_loop(cand_agent, data["X_train_scaled"], data["y_train"], timesteps=4000, batch_size=params["batch_size"], name="Stage1-Init")
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(params, val_acc=val_acc, trial_type="Initial")
        print(f"  [Stage 1 Cand {idx:2d}/12] Val Acc: {val_acc:.4f} | Params: {params}")

        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Evaluate 6 GRU-guided candidates
    for it in range(1, 7):
        tuner.train_controller_on_history(epochs=25)
        exploration_noise = max(0.04, 0.10 / (1 + 0.15 * it))
        proposed_params = tuner.propose_candidate(exploration_noise=exploration_noise)

        trial_id = len(initial_candidates) + it
        cand_seed = candidate_seed_base + trial_id
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)

        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(cand_actor, cand_critic, learning_rate=proposed_params["learning_rate"], gamma=proposed_params["gamma"], tau=proposed_params["tau"])

        train_ddpg_loop(cand_agent, data["X_train_scaled"], data["y_train"], timesteps=4000, batch_size=proposed_params["batch_size"], name="Stage1-GRU")
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(proposed_params, val_acc=val_acc, trial_type="GRU-Guided")
        print(f"  [Stage 1 Cand {trial_id:2d}/12] Val Acc: {val_acc:.4f} | Params: {proposed_params}")

        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # STAGE 2: FULL-BUDGET RE-EVALUATION (Top 3 Stage 1 + Baseline)
    # -----------------------------------------------------------------
    print("\n[STAGE 2: FULL-BUDGET RE-EVALUATION] Selecting Top 3 Stage-1 + Baseline...")
    sorted_trials = sorted(tuner.trials, key=lambda t: t["score"], reverse=True)

    baseline_params = {"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005}

    def is_same_config(p1, p2):
        return (abs(p1["learning_rate"] - p2["learning_rate"]) < 1e-6 and
                p1["batch_size"] == p2["batch_size"] and
                abs(p1["gamma"] - p2["gamma"]) < 1e-4 and
                abs(p1["tau"] - p2["tau"]) < 1e-5)

    # Pick top 3 Stage-1 candidates (distinct from baseline)
    top_candidates = []
    for t in sorted_trials:
        if not is_same_config(t["params"], baseline_params):
            top_candidates.append(t)
            if len(top_candidates) == 3:
                break

    stage2_configs = [
        {"config_id": 1, "source": "Baseline Reference", "params": baseline_params, "stage1_acc": next((t["score"] for t in tuner.trials if is_same_config(t["params"], baseline_params)), None)},
    ]
    for i, c in enumerate(top_candidates, start=2):
        stage2_configs.append({
            "config_id": i,
            "source": f"Stage-1 Rank {sorted_trials.index(c) + 1} ({c['trial_type']})",
            "params": c["params"],
            "stage1_acc": c["score"],
        })

    assert len(stage2_configs) == 4, f"Stage 2 must have exactly 4 configs, got {len(stage2_configs)}"

    print(f"Stage 2 evaluated configurations (Seed={STAGE2_SEED}, Budget=15,000 steps each):")
    for cfg in stage2_configs:
        print(f"  Config {cfg['config_id']}: {cfg['source']:<30} | Stage-1 Acc: {cfg['stage1_acc']} | {cfg['params']}")

    # Train each Stage-2 configuration from scratch for 15,000 steps with STAGE2_SEED
    stage2_results = []
    for cfg in stage2_configs:
        random.seed(STAGE2_SEED)
        np.random.seed(STAGE2_SEED)
        torch.manual_seed(STAGE2_SEED)

        p = cfg["params"]
        c_actor = MLPActor(state_dim=260, hidden_dim=256)
        c_critic = MLPCritic(state_dim=260, hidden_dim=256)
        c_agent = DDPGAgent(c_actor, c_critic, learning_rate=p["learning_rate"], gamma=p["gamma"], tau=p["tau"])

        train_ddpg_loop(c_agent, data["X_train_scaled"], data["y_train"], timesteps=15000, batch_size=p["batch_size"], name=f"Stage2-Cfg{cfg['config_id']}")
        val_actions = c_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc_15k = float((val_preds == data["y_val"]).mean())

        cfg_res = copy.deepcopy(cfg)
        cfg_res["val_acc_15k"] = val_acc_15k
        stage2_results.append(cfg_res)
        print(f"  [Stage 2 Config {cfg['config_id']}] 15,000-Step Full Val Accuracy: {val_acc_15k:.4f}")

        del c_agent, c_actor, c_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # MODEL 7 FINAL SELECTION: Highest 15,000-step validation accuracy
    # -----------------------------------------------------------------
    best_stage2 = max(stage2_results, key=lambda c: c["val_acc_15k"])
    selected_params = best_stage2["params"]
    print(f"\n[SELECTION] Best Stage-2 Configuration: Config {best_stage2['config_id']} ({best_stage2['source']})")
    print(f"  Selected Hyperparameters: {selected_params}")
    print(f"  15,000-step Validation Accuracy: {best_stage2['val_acc_15k']:.4f}")

    # -----------------------------------------------------------------
    # FINAL MODEL 7 TRAINING (1 fresh model, 15,000 steps, FINAL_SEED)
    # -----------------------------------------------------------------
    print(f"\n[FINAL TRAINING] Training fresh Model 7 with FINAL_SEED = {FINAL_SEED} for 15,000 steps...")
    random.seed(FINAL_SEED)
    np.random.seed(FINAL_SEED)
    torch.manual_seed(FINAL_SEED)

    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(final_actor, final_critic, learning_rate=selected_params["learning_rate"], gamma=selected_params["gamma"], tau=selected_params["tau"])

    train_ddpg_loop(final_agent, data["X_train_scaled"], data["y_train"], timesteps=15000, batch_size=selected_params["batch_size"], name="Final-Model7")

    # -----------------------------------------------------------------
    # FINAL TEST (Evaluated once on untouched test set at 0.50 threshold)
    # -----------------------------------------------------------------
    print("\n[FINAL TEST] Evaluating untouched test set (10,000 samples at threshold 0.50)...")
    test_actions = final_agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)

    metrics = evaluate_predictions(data["y_test"], test_preds, y_prob=test_actions, action_values=test_actions)

    print("\n" + "=" * 85)
    print("MODEL 7: DDPG + GRU (CORRECTED RUN) TEST RESULTS")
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


if __name__ == "__main__":
    main()

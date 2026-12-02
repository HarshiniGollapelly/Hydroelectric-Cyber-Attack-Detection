"""
run_model3_standalone.py - Standalone, Complete Implementation of Model 3: DDPG Baseline.

This script is 100% self-contained and runnable independently:
- Data loading from data/processed/cleaned_dataset.csv (100,000 rows, 260 features + Label)
- Chronological 80k/10k/10k split (Train: 0:80000, Val: 80000:90000, Test: 90000:100000)
- StandardScaler fitted strictly on training data
- Point-in-time tabular state representation (state_dim = 260)
- Actor: Linear(260->256) -> LayerNorm -> ReLU -> Linear(256->256) -> LayerNorm -> ReLU -> Linear(256->1) -> Sigmoid
- Critic: Linear(261->256) -> LayerNorm -> ReLU -> Linear(256->256) -> LayerNorm -> ReLU -> Linear(256->1)
- DDPG Replay Buffer (capacity 40,000), 1,000 warm-up steps
- Reward: 1.0 - 4(a - y)^2 + bonus(+1 if correct else -1)
- Training: 15,000 steps, batch size 128, lr=0.0003, gamma=0.95, tau=0.005, noise_std=0.152, seed=42
- Test evaluation on untouched test set at fixed threshold 0.50
- Continuous action values used for ROC-AUC
- Official locked benchmark: Accuracy = 0.6088, F1 = 0.5528, ROC-AUC = 0.6743
"""

import os
import sys
import time
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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
# 1. ARCHITECTURE DEFINITIONS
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


# ---------------------------------------------------------------------
# 2. REPLAY BUFFER
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# 3. DDPG AGENT
# ---------------------------------------------------------------------

class DDPGAgent:
    def __init__(
        self,
        actor,
        critic,
        learning_rate=0.0003,
        gamma=0.95,
        tau=0.005,
        noise_std=0.152,
        device="cpu"
    ):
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


# ---------------------------------------------------------------------
# 4. REWARD FUNCTION
# ---------------------------------------------------------------------

def calculate_ddpg_reward(action, label):
    a_val = float(np.asarray(action).ravel()[0])
    l_val = float(np.asarray(label).ravel()[0])
    dist_penalty = 1.0 - 4.0 * ((a_val - l_val) ** 2)
    binary_pred = 1 if a_val >= 0.50 else 0
    step_bonus = 1.0 if binary_pred == int(l_val) else -1.0
    return float(dist_penalty + step_bonus)


# ---------------------------------------------------------------------
# 5. DATA PIPELINE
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

    train_end = 80000
    val_end = 90000

    X_train_raw = X_df.iloc[:train_end].to_numpy(dtype=np.float32)
    y_train = y[:train_end]

    X_val_raw = X_df.iloc[train_end:val_end].to_numpy(dtype=np.float32)
    y_val = y[train_end:val_end]

    X_test_raw = X_df.iloc[val_end:].to_numpy(dtype=np.float32)
    y_test = y[val_end:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    return {
        "X_train_scaled": X_train_scaled,
        "y_train": y_train,
        "X_val_scaled": X_val_scaled,
        "y_val": y_val,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
    }


# ---------------------------------------------------------------------
# 6. EVALUATION FUNCTION
# ---------------------------------------------------------------------

def evaluate_predictions(y_true, y_pred, y_prob, action_values=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    else:
        tn, fp, fn, tp = int(cm[0, 0]), 0, 0, 0
        spec = 1.0

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.5

    act_stats = {}
    if action_values is not None:
        act_stats = {
            "min": float(np.min(action_values)),
            "max": float(np.max(action_values)),
            "mean": float(np.mean(action_values)),
            "std": float(np.std(action_values)),
            "median": float(np.median(action_values)),
        }

    return {
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1 Score": float(f1),
        "Specificity": float(spec),
        "MCC": float(mcc),
        "ROC-AUC": float(auc),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Confusion Matrix": cm.tolist(),
        "Actual Distribution": {str(k): int(v) for k, v in zip(*np.unique(y_true, return_counts=True))},
        "Predicted Distribution": {str(k): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))},
        "Action Stats": act_stats,
    }


# ---------------------------------------------------------------------
# 7. MAIN RUNNER
# ---------------------------------------------------------------------

def main():
    print("=" * 80)
    print("MODEL 3: DDPG TABULAR BASELINE (STANDALONE RUNNER)")
    print("=" * 80)

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("\n[1/4] Loading canonical data...")
    data = load_canonical_data()
    print(f"  Train : {data['X_train_scaled'].shape} | Labels: {np.bincount(data['y_train'])}")
    print(f"  Val   : {data['X_val_scaled'].shape}   | Labels: {np.bincount(data['y_val'])}")
    print(f"  Test  : {data['X_test_scaled'].shape}  | Labels: {np.bincount(data['y_test'])}")

    print("\n[2/4] Initializing Actor & Critic networks...")
    actor = MLPActor(state_dim=260, hidden_dim=256)
    critic = MLPCritic(state_dim=260, hidden_dim=256)
    agent = DDPGAgent(
        actor=actor,
        critic=critic,
        learning_rate=0.0003,
        gamma=0.95,
        tau=0.005,
        noise_std=0.152,
        device="cpu"
    )

    print("\n[3/4] Training DDPG Agent for 15,000 steps...")
    start_time = time.time()
    X_train = data["X_train_scaled"]
    y_train = data["y_train"]

    buffer = ReplayBuffer(capacity=min(40000, len(X_train)), state_dim=260)
    n_init = min(1000, len(X_train))
    init_idx = np.random.randint(0, len(X_train), size=n_init)
    for idx in init_idx:
        s = X_train[idx]
        y = y_train[idx]
        a = np.random.uniform(0.0, 1.0, size=(1,)).astype(np.float32)
        r = calculate_ddpg_reward(a, y)
        buffer.add(s, a, r, np.zeros_like(s), done=1.0)

    timesteps = 15000
    batch_size = 128
    sample_indices = np.random.randint(0, len(X_train), size=timesteps)
    for step, idx in enumerate(sample_indices):
        s = X_train[idx]
        y = y_train[idx]
        a = agent.select_action(s, noise=True)
        r = calculate_ddpg_reward(a, y)
        buffer.add(s, a.reshape(1), r, np.zeros_like(s), done=1.0)

        if step % 2 == 0:
            agent.update(buffer, batch_size=batch_size)

        if (step + 1) % 3000 == 0 or (step + 1) == timesteps:
            elapsed = time.time() - start_time
            print(f"  Step {step + 1:,}/{timesteps:,} ({(step + 1) / timesteps * 100:.0f}%) | Elapsed: {elapsed:.1f}s")

    train_min = (time.time() - start_time) / 60
    print(f"Training complete. Total time: {train_min:.2f} min")

    print("\n[4/4] Evaluating untouched test set (10,000 samples at threshold 0.50)...")
    test_actions = agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)

    metrics = evaluate_predictions(
        data["y_test"], test_preds, y_prob=test_actions, action_values=test_actions
    )

    print("\n" + "=" * 80)
    print("MODEL 3: DDPG OFFICIAL BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Accuracy    : {metrics['Accuracy']:.4f} (Expected: 0.6088)")
    print(f"Precision   : {metrics['Precision']:.4f} (Expected: 0.5298)")
    print(f"Recall      : {metrics['Recall']:.4f} (Expected: 0.5779)")
    print(f"F1 Score    : {metrics['F1 Score']:.4f} (Expected: 0.5528)")
    print(f"Specificity : {metrics['Specificity']:.4f} (Expected: 0.6310)")
    print(f"MCC         : {metrics['MCC']:.4f} (Expected: 0.2069)")
    print(f"ROC-AUC     : {metrics['ROC-AUC']:.4f} (Expected: 0.6743)")
    print(f"Confusion Matrix: TN={metrics['TN']}, FP={metrics['FP']}, FN={metrics['FN']}, TP={metrics['TP']}")
    print(f"Action Stats    : {metrics['Action Stats']}")
    print("=" * 80)


if __name__ == "__main__":
    main()

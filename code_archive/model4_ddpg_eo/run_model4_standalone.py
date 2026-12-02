"""
run_model4_standalone.py - Standalone, Complete Implementation of Model 4: DDPG + EO.

This script is 100% self-contained and runnable independently:
- Canonical data pipeline (data/processed/cleaned_dataset.csv, 80k/10k/10k chronological split)
- StandardScaler fitted strictly on training data
- Point-in-time tabular state representation (state_dim = 260)
- Actor: Linear(260->256) -> LayerNorm -> ReLU -> Linear(256->256) -> LayerNorm -> ReLU -> Linear(256->1) -> Sigmoid
- Critic: Linear(261->256) -> LayerNorm -> ReLU -> Linear(256->256) -> LayerNorm -> ReLU -> Linear(256->1)
- Equilibrium Optimizer (EO) hyperparameter optimization:
  - Population size: 5
  - Iterations: 2
  - Candidate steps: 4,000 environment steps
  - Fitness function: Validation accuracy on full 10,000 validation samples at threshold 0.50
  - Test set strictly isolated (never accessed during optimization)
  - Search Space:
      learning_rate: [0.0001, 0.001] (log scale)
      batch_size:    [64, 256] (integer)
      gamma:         [0.90, 0.999] (float)
      tau:           [0.001, 0.01] (float)
- Final Model Training: 15,000 steps with locked best hyperparameters and seed 42
- Test evaluation on untouched test set at fixed threshold 0.50
- Continuous action values used for ROC-AUC
- Official locked benchmark: Accuracy = 0.5988, F1 = 0.6020, ROC-AUC = 0.6916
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
# 2. EQUILIBRIUM OPTIMIZER (EO)
# ---------------------------------------------------------------------

class EquilibriumOptimizer:
    """
    Equilibrium Optimizer (Faramarzi et al., 2020) for Hyperparameter Optimization.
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

        C_eq1, C_eq2, C_eq3, C_eq4 = pop[0].copy(), pop[min(1, self.pop_size - 1)].copy(), pop[min(2, self.pop_size - 1)].copy(), pop[min(3, self.pop_size - 1)].copy()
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
            C_eq2, C_eq3, C_eq4 = pop[min(1, self.pop_size - 1)].copy(), pop[min(2, self.pop_size - 1)].copy(), pop[min(3, self.pop_size - 1)].copy()

            history.append({"iteration": it, "best_fitness": fit_eq1, "best_params": self._decode_candidate(C_eq1)})

        return self._decode_candidate(C_eq1), fit_eq1, history


# ---------------------------------------------------------------------
# 3. DATA AND EVALUATION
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
# 4. MAIN RUNNER
# ---------------------------------------------------------------------

def main():
    print("=" * 80)
    print("MODEL 4: DDPG + EO (STANDALONE RUNNER)")
    print("=" * 80)

    data = load_canonical_data()
    param_bounds = {
        "learning_rate": (float(np.log(0.0001)), float(np.log(0.001))),
        "gamma": (0.90, 0.999),
        "tau": (0.001, 0.01),
        "batch_size": (64, 256),
    }
    param_types = {
        "learning_rate": "log_float",
        "gamma": float,
        "tau": float,
        "batch_size": int,
    }

    def eval_candidate(params, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        actor = MLPActor(state_dim=260, hidden_dim=256)
        critic = MLPCritic(state_dim=260, hidden_dim=256)
        agent = DDPGAgent(actor, critic, learning_rate=params["learning_rate"], gamma=params["gamma"], tau=params["tau"])
        train_ddpg_loop(agent, data["X_train_scaled"], data["y_train"], timesteps=4000, batch_size=params["batch_size"], name="DDPG+EO-Cand")
        val_actions = agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        return float((val_preds == data["y_val"]).mean())

    eo = EquilibriumOptimizer(
        eval_fn=eval_candidate, param_bounds=param_bounds, param_types=param_types,
        pop_size=5, max_iter=2, seed=42, maximize=True
    )
    init_cand = {"learning_rate": 0.0003, "gamma": 0.95, "tau": 0.005, "batch_size": 128}
    best_params, best_fit, history = eo.optimize(initial_candidate=init_cand)

    print(f"\nBest Hyperparameters Found: {best_params} (Val Accuracy: {best_fit:.4f})")

    # Final training
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(final_actor, final_critic, learning_rate=best_params["learning_rate"], gamma=best_params["gamma"], tau=best_params["tau"])
    train_ddpg_loop(final_agent, data["X_train_scaled"], data["y_train"], timesteps=15000, batch_size=best_params["batch_size"], name="DDPG+EO-Final")

    test_actions = final_agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)
    metrics = evaluate_predictions(data["y_test"], test_preds, y_prob=test_actions, action_values=test_actions)

    print("\n" + "=" * 80)
    print("MODEL 4: DDPG + EO OFFICIAL BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Accuracy    : {metrics['Accuracy']:.4f} (Expected: 0.5988)")
    print(f"Precision   : {metrics['Precision']:.4f} (Expected: 0.5146)")
    print(f"Recall      : {metrics['Recall']:.4f} (Expected: 0.7251)")
    print(f"F1 Score    : {metrics['F1 Score']:.4f} (Expected: 0.6020)")
    print(f"Specificity : {metrics['Specificity']:.4f} (Expected: 0.5079)")
    print(f"MCC         : {metrics['MCC']:.4f} (Expected: 0.2337)")
    print(f"ROC-AUC     : {metrics['ROC-AUC']:.4f} (Expected: 0.6916)")
    print(f"Confusion Matrix: TN={metrics['TN']}, FP={metrics['FP']}, FN={metrics['FN']}, TP={metrics['TP']}")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
ddpg_models.py - Complete Implementation of Deep Deterministic Policy Gradient (DDPG) Models:
3. DDPG (MLP Actor-Critic)
4. DDPG + EO (Equilibrium Optimizer Hyperparameter Optimization)
7. DDPG + GRU (External GRU Hyperparameter Tuner -> Official Model 3 DDPG)
8. DDPG + GRU + EO (Recurrent GRU Actor-Critic + EO)

For every DDPG model:
- State: Scaled cybersecurity feature vector (260,) or temporal sequence (10, 260)
- Action: Continuous scalar in [0.0, 1.0] (near 0 = Normal, near 1 = Attack)
- Reward: 1.0 - 4(a - y)^2 + accuracy bonus
- Decision Threshold: a >= 0.5 -> Class 1, else Class 0
- Action statistics: min, max, mean, std, median
"""

import os
import copy
import time
import json
import gc
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.eo_optimizer import EquilibriumOptimizer
from src.metrics import evaluate_model_performance
from src.gru_tuner import DDPGGRUHyperparameterTuner


# =====================================================================
# 1. NETWORKS: MLP ACTOR-CRITIC (DDPG & DDPG + EO)
# =====================================================================

class MLPActor(nn.Module):
    """Deterministic policy network mapping feature vector to action in [0, 1]."""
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
            nn.Sigmoid()  # Guarantees action in [0, 1]
        )

    def forward(self, state):
        return self.net(state)


class MLPCritic(nn.Module):
    """Q-value network evaluating state-action pairs."""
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


# =====================================================================
# 2. NETWORKS: GRU ACTOR-CRITIC (DDPG + GRU & DDPG + GRU + EO)
# =====================================================================

class GRUActor(nn.Module):
    """Recurrent policy network using GRU to extract temporal features."""
    def __init__(self, feature_dim=260, gru_units=64, dense_units=64):
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=gru_units,
            batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(gru_units, dense_units),
            nn.LayerNorm(dense_units),
            nn.ReLU(),
            nn.Linear(dense_units, 1),
            nn.Sigmoid()
        )

    def forward(self, sequence):
        if sequence.dim() == 2:
            sequence = sequence.unsqueeze(1)
        gru_out, _ = self.gru(sequence)
        last_hidden = gru_out[:, -1, :]
        return self.head(last_hidden)


class GRUCritic(nn.Module):
    """Recurrent Q-value network using GRU for state and evaluating action."""
    def __init__(self, feature_dim=260, gru_units=64, dense_units=64):
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=gru_units,
            batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(gru_units + 1, dense_units),
            nn.LayerNorm(dense_units),
            nn.ReLU(),
            nn.Linear(dense_units, 1)
        )

    def forward(self, sequence, action):
        if sequence.dim() == 2:
            sequence = sequence.unsqueeze(1)
        gru_out, _ = self.gru(sequence)
        last_hidden = gru_out[:, -1, :]
        sa = torch.cat([last_hidden, action], dim=-1)
        return self.head(sa)


# =====================================================================
# 3. REPLAY BUFFER
# =====================================================================

class ReplayBuffer:
    def __init__(self, capacity=40000, is_sequence=False, state_dim=260, seq_len=10):
        self.capacity = capacity
        self.is_sequence = is_sequence
        if is_sequence:
            self.states = np.zeros((capacity, seq_len, state_dim), dtype=np.float32)
            self.next_states = np.zeros((capacity, seq_len, state_dim), dtype=np.float32)
        else:
            self.states = np.zeros((capacity, state_dim), dtype=np.float32)
            self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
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


# =====================================================================
# 4. DDPG AGENT
# =====================================================================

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
            if s_tensor.dim() == (2 if isinstance(self.actor, GRUActor) else 1):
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

        # 1. Update Critic
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_y = rewards + (1.0 - dones) * self.gamma * target_q

        current_q = self.critic(states, actions)
        critic_loss = self.criterion(current_q, target_y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 2. Update Actor
        pred_actions = self.actor(states)
        actor_loss = -self.critic(states, pred_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 3. Soft Update Target Networks
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        return float(critic_loss.item()), float(actor_loss.item())

    def predict_all(self, states, batch_size=512):
        """Vectorized deterministic policy inference."""
        self.actor.eval()
        actions = []
        n = len(states)
        with torch.no_grad():
            for i in range(0, n, batch_size):
                batch_s = torch.as_tensor(states[i : i + batch_size], dtype=torch.float32, device=self.device)
                acts = self.actor(batch_s).cpu().numpy().ravel()
                actions.append(acts)
        return np.concatenate(actions)


# =====================================================================
# 5. ENVIRONMENT & REWARD
# =====================================================================

def calculate_ddpg_reward(action, label):
    """
    Reward function:
    1.0 - 4(a - y)^2 + bonus(a, y)
    """
    a_val = float(np.asarray(action).ravel()[0])
    l_val = float(np.asarray(label).ravel()[0])
    dist_penalty = 1.0 - 4.0 * ((a_val - l_val) ** 2)
    binary_pred = 1 if a_val >= 0.5 else 0
    step_bonus = 1.0 if binary_pred == int(l_val) else -1.0
    return float(dist_penalty + step_bonus)


def train_ddpg_loop(agent, X_train, y_train, timesteps=15000, batch_size=128, is_seq=False, name="DDPG"):
    """Fast vectorized training loop for DDPG agents with milestone progress logging."""
    state_dim = X_train.shape[-1]
    seq_len = X_train.shape[1] if is_seq else 1
    buffer = ReplayBuffer(capacity=min(40000, len(X_train)), is_sequence=is_seq, state_dim=state_dim, seq_len=seq_len)

    # Pre-populate buffer with initial exploration
    n_init = min(1000, len(X_train))
    init_indices = np.random.randint(0, len(X_train), size=n_init)
    for idx in init_indices:
        s = X_train[idx]
        y = y_train[idx]
        a = np.random.uniform(0.0, 1.0, size=(1,)).astype(np.float32)
        r = calculate_ddpg_reward(a, y)
        next_s = np.zeros_like(s)
        buffer.add(s, a, r, next_s, done=1.0)

    # Training steps
    report_interval = max(1000, timesteps // 5)
    start_time = time.time()
    sample_indices = np.random.randint(0, len(X_train), size=timesteps)

    for step, idx in enumerate(sample_indices):
        s = X_train[idx]
        y = y_train[idx]
        a = agent.select_action(s, noise=True)
        r = calculate_ddpg_reward(a, y)
        next_s = np.zeros_like(s)
        buffer.add(s, a.reshape(1), r, next_s, done=1.0)

        if step % 2 == 0:
            agent.update(buffer, batch_size=batch_size)

        if (step + 1) % report_interval == 0 or (step + 1) == timesteps:
            elapsed = time.time() - start_time
            pct = (step + 1) / timesteps * 100
            print(f"  [{name}] Step {step + 1:,}/{timesteps:,} ({pct:.0f}%) | Elapsed: {elapsed:.1f}s", flush=True)

    return agent


# =====================================================================
# 6. MODEL TRAINERS & EVALUATORS
# =====================================================================

def train_and_eval_ddpg(data, timesteps=15000, batch_size=128, lr=0.0003, gamma=0.95, tau=0.005, noise_std=0.152):
    """Train and evaluate Model 3: DDPG."""
    print("\n==================================================", flush=True)
    print("MODEL 3/8: DDPG", flush=True)
    print("==================================================", flush=True)
    print("Starting training...", flush=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    start_time = time.time()
    actor = MLPActor(state_dim=260, hidden_dim=256)
    critic = MLPCritic(state_dim=260, hidden_dim=256)
    agent = DDPGAgent(actor, critic, learning_rate=lr, gamma=gamma, tau=tau, noise_std=noise_std)

    train_ddpg_loop(agent, data["X_train_scaled"], data["y_train"], timesteps=timesteps, batch_size=batch_size, is_seq=False, name="DDPG")
    train_duration = (time.time() - start_time) / 60
    print(f"DDPG training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    print("Starting test evaluation on untouched test set...", flush=True)
    test_actions = agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.5).astype(int)

    metrics = evaluate_model_performance(
        data["y_test"], test_preds, y_prob=test_actions, model_name="DDPG", action_values=test_actions
    )
    metrics["training_time_min"] = round(train_duration, 2)
    
    os.makedirs("models", exist_ok=True)
    torch.save(agent.actor.state_dict(), "models/03_ddpg_actor.pt")
    torch.save(agent.critic.state_dict(), "models/03_ddpg_critic.pt")
    print("  [SAVED] Actor & Critic weights saved to models/03_ddpg_actor.pt and models/03_ddpg_critic.pt", flush=True)
    print("DDPG evaluation completed.", flush=True)
    return agent, metrics


def train_and_eval_ddpg_eo(data, eo_pop=5, eo_iter=2, candidate_steps=4000, final_steps=15000, noise_std=0.152):
    """Optimize and evaluate Model 4: DDPG + EO."""
    print("\n==================================================", flush=True)
    print("MODEL 4/8: DDPG + EO", flush=True)
    print("==================================================", flush=True)
    print("Starting EO hyperparameter optimization...", flush=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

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
        # 1-4. Candidate-specific deterministic seed reset
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # 5-7. Create fresh actor, critic, and DDPG agent
        actor = MLPActor(state_dim=260, hidden_dim=256)
        critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(
            actor, critic,
            learning_rate=params["learning_rate"],
            gamma=params["gamma"],
            tau=params["tau"],
            noise_std=noise_std
        )
        # 8-9. Fresh replay buffer & train ONLY on training data
        train_ddpg_loop(
            cand_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=candidate_steps,
            batch_size=params["batch_size"],
            is_seq=False,
            name="DDPG+EO-Cand"
        )
        # 10-12. Evaluate ONLY on FULL validation data at threshold 0.50
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        acc = float((val_preds == data["y_val"]).mean())
        return acc

    eo = EquilibriumOptimizer(
        eval_fn=eval_candidate,
        param_bounds=param_bounds,
        param_types=param_types,
        pop_size=eo_pop,
        max_iter=eo_iter,
        seed=42,
        maximize=True,
    )
    init_cand = {
        "learning_rate": float(np.log(0.0003)),
        "gamma": 0.95,
        "tau": 0.005,
        "batch_size": 128,
    }
    best_params, best_fit, eo_history = eo.optimize(initial_candidate=init_cand)

    print(f"\nBest parameters found: {best_params}", flush=True)
    print("Training final DDPG + EO model with locked parameters...", flush=True)

    # Reset seed to 42 for deterministic final training
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    start_time = time.time()
    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(
        final_actor, final_critic,
        learning_rate=best_params["learning_rate"],
        gamma=best_params["gamma"],
        tau=best_params["tau"],
        noise_std=noise_std
    )
    train_ddpg_loop(final_agent, data["X_train_scaled"], data["y_train"], timesteps=final_steps, batch_size=best_params["batch_size"], is_seq=False, name="DDPG+EO-Final")
    train_duration = (time.time() - start_time) / 60
    print(f"Final DDPG + EO training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    print("Starting test evaluation on untouched test set...", flush=True)
    test_actions = final_agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)

    metrics = evaluate_model_performance(
        data["y_test"], test_preds, y_prob=test_actions, model_name="DDPG + EO", action_values=test_actions
    )
    metrics["eo_history"] = eo_history
    metrics["all_evaluations"] = getattr(eo, "all_evaluations", [])
    metrics["best_hyperparameters"] = best_params
    metrics["training_time_min"] = round(train_duration, 2)
    metrics["locked_threshold"] = 0.50
    metrics["validation_fitness"] = float(best_fit)
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    torch.save(final_agent.actor.state_dict(), "models/04_ddpg_eo_actor.pt")
    torch.save(final_agent.critic.state_dict(), "models/04_ddpg_eo_critic.pt")
    print("  [SAVED] Actor & Critic weights saved to models/04_ddpg_eo_actor.pt and models/04_ddpg_eo_critic.pt", flush=True)

    eo_params_path = "output/04_ddpg_eo_params.json"
    with open(eo_params_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_hyperparameters": best_params,
            "validation_fitness": float(best_fit),
            "locked_threshold": 0.50,
            "eo_history": eo_history,
            "all_evaluations": getattr(eo, "all_evaluations", [])
        }, f, indent=2)
    print(f"  [SAVED] EO parameters saved to {eo_params_path}", flush=True)

    print("DDPG + EO evaluation completed.", flush=True)
    return final_agent, metrics


def train_and_eval_ddpg_gru(
    data,
    n_initial=6,
    n_gru=6,
    candidate_steps=4000,
    final_steps=15000,
    noise_std=0.152,
    candidate_seed_base=7100,
    stage2_steps=15000,
    stage2_seed=7200,
    final_seed=7007
):
    """
    Train and evaluate Model 7: DDPG + GRU (Methodologically Correct Two-Stage Budget).
    Methodology:
    - Official Model 3 DDPG baseline architecture (MLPActor + MLPCritic) is strictly reused.
    - Input state is 2D point-in-time scaled tabular feature vector of shape (260,).
    - GRU operates STRICTLY as an external meta-learning hyperparameter tuner.
    - GRU is NOT inside the DDPG Actor, Critic, or final classifier.
    - Search parameters: learning_rate (log-scale), batch_size (int), gamma (float), tau (float).
    - Stage 1 (Screening): 12 candidates (6 initial + 6 GRU-guided) trained for candidate_steps (4,000).
        Candidate fitness is validation accuracy on all 10,000 validation samples at fixed threshold 0.50.
        Uses deterministic candidate seeds (7101-7112).
    - Stage 2 (Full-Budget Re-Evaluation): Top 3 Stage-1 candidates + DDPG baseline (4 configs total).
        Trained fresh from scratch for stage2_steps (15,000) using common seed stage2_seed (7200).
        Evaluated on all 10,000 validation samples at fixed threshold 0.50.
    - Final Selection: Configuration with highest 15,000-step validation accuracy from Stage 2.
    - Final Model 7 training uses a dedicated deterministic seed (final_seed=7007), distinct from Model 3 (seed=42).
    - Memory is explicitly released (del + gc.collect()) after every candidate evaluation.
    - Test data is strictly isolated and evaluated exactly once after final model training.
    """
    print("\n==================================================", flush=True)
    print("MODEL 7/8: DDPG + GRU (External GRU Tuner -> Fresh Model 3 DDPG)", flush=True)
    print("==================================================", flush=True)
    print("Starting GRU-guided hyperparameter tuning for DDPG...", flush=True)

    start_time = time.time()
    tuner = DDPGGRUHyperparameterTuner(seed=final_seed)

    # Diverse initial candidate set (6 candidates spanning search space)
    initial_candidates = [
        {"learning_rate": 0.00030, "batch_size": 128, "gamma": 0.950, "tau": 0.0050},  # 1. Baseline reference
        {"learning_rate": 0.00010, "batch_size": 64,  "gamma": 0.900, "tau": 0.0010},  # 2. Conservative / small batch
        {"learning_rate": 0.00100, "batch_size": 256, "gamma": 0.999, "tau": 0.0100},  # 3. High capacity / large batch
        {"learning_rate": 0.00015, "batch_size": 192, "gamma": 0.920, "tau": 0.0030},  # 4. Moderate discount
        {"learning_rate": 0.00060, "batch_size": 96,  "gamma": 0.975, "tau": 0.0070},  # 5. Higher LR & tau
        {"learning_rate": 0.00045, "batch_size": 224, "gamma": 0.940, "tau": 0.0090},  # 6. Balanced broad
    ]

    # Evaluate initial candidates
    print(f"\n[GRU Tuner] Evaluating {len(initial_candidates)} initial DDPG candidates...", flush=True)
    for idx, params in enumerate(initial_candidates, start=1):
        cand_seed = candidate_seed_base + idx
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cand_seed)

        print(f"  [Init Cand {idx}/{len(initial_candidates)}] Params: {params} (Seed: {cand_seed})", flush=True)
        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(
            cand_actor, cand_critic,
            learning_rate=params["learning_rate"],
            gamma=params["gamma"],
            tau=params["tau"],
            noise_std=noise_std
        )

        train_ddpg_loop(
            cand_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=candidate_steps,
            batch_size=params["batch_size"],
            is_seq=False,
            name="DDPG+GRU-Cand"
        )

        # Evaluate strictly on FULL validation data (10,000 samples) at fixed threshold 0.50
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(params, val_loss=0.0, val_acc=val_acc, trial_type="Initial")
        print(f"      -> Full Val Accuracy: {val_acc:.4f} ({val_acc * 100:.2f}%)", flush=True)

        # Memory cleanup after every candidate
        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # GRU-guided proposal iterations
    print(f"\n[GRU Tuner] Starting {n_gru} GRU-guided proposal iterations...", flush=True)
    for it in range(1, n_gru + 1):
        # 1. Train GRU controller on accumulated history
        controller_loss = tuner.train_controller_on_history(epochs=25)

        # 2. Propose new candidate using GRU
        exploration_noise = max(0.04, 0.10 / (1 + 0.15 * it))
        proposed_params = tuner.propose_candidate(exploration_noise=exploration_noise)
        trial_id = len(initial_candidates) + it
        cand_seed = candidate_seed_base + trial_id
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cand_seed)

        print(f"  [GRU Iter {it}/{n_gru}] Proposed: {proposed_params} (Seed: {cand_seed}, Loss: {controller_loss:.5f})", flush=True)

        # 3. Train candidate DDPG
        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(
            cand_actor, cand_critic,
            learning_rate=proposed_params["learning_rate"],
            gamma=proposed_params["gamma"],
            tau=proposed_params["tau"],
            noise_std=noise_std
        )

        train_ddpg_loop(
            cand_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=candidate_steps,
            batch_size=proposed_params["batch_size"],
            is_seq=False,
            name="DDPG+GRU-Cand"
        )

        # 4. Evaluate strictly on FULL validation data
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(proposed_params, val_loss=0.0, val_acc=val_acc, trial_type="GRU-Guided")
        print(f"      -> Full Val Accuracy: {val_acc:.4f} ({val_acc * 100:.2f}%)", flush=True)

        # Memory cleanup after every candidate
        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =================================================================
    # STAGE 2: FULL-BUDGET RE-EVALUATION (15,000 steps each)
    # =================================================================
    print(f"\n==================================================", flush=True)
    print(f"[STAGE 2: FULL-BUDGET RE-EVALUATION] Starting {stage2_steps:,}-step evaluation...", flush=True)
    print(f"==================================================", flush=True)

    baseline_params = {"learning_rate": 0.0003, "batch_size": 128, "gamma": 0.95, "tau": 0.005}

    def is_same_params(p1, p2):
        return (
            abs(p1["learning_rate"] - p2["learning_rate"]) < 1e-6
            and p1["batch_size"] == p2["batch_size"]
            and abs(p1["gamma"] - p2["gamma"]) < 1e-4
            and abs(p1["tau"] - p2["tau"]) < 1e-5
        )

    # Sort Stage 1 trials by score (validation accuracy) descending
    sorted_trials = sorted(tuner.trials, key=lambda t: t["score"], reverse=True)

    # Extract Top 3 non-baseline candidates so that with baseline we have exactly 4 distinct configurations
    top_candidates = []
    for t in sorted_trials:
        if not is_same_params(t["params"], baseline_params):
            top_candidates.append(t)
            if len(top_candidates) == 3:
                break

    # Build Stage 2 configurations list (exactly 4 configurations)
    stage2_configs = [
        {
            "config_id": 1,
            "source": "Baseline Reference",
            "params": baseline_params,
            "stage1_acc": next((t["score"] for t in tuner.trials if is_same_params(t["params"], baseline_params)), None),
        }
    ]
    for i, c in enumerate(top_candidates, start=2):
        stage2_configs.append({
            "config_id": i,
            "source": f"Stage-1 Rank {sorted_trials.index(c) + 1} ({c['trial_type']}, Trial {c['trial_id']})",
            "params": c["params"],
            "stage1_acc": c["score"],
        })

    assert len(stage2_configs) == 4, f"Stage 2 must have exactly 4 configurations, got {len(stage2_configs)}"

    print(f"\nStage 2 Configurations to be evaluated for {stage2_steps:,} steps each (Seed: {stage2_seed}):", flush=True)
    for cfg in stage2_configs:
        p = cfg["params"]
        p_str = f"lr={p['learning_rate']:.6f}, bs={p['batch_size']}, gamma={p['gamma']:.4f}, tau={p['tau']:.5f}"
        print(f"  Config {cfg['config_id']}: {cfg['source']:<35} | Stage-1 Acc (4k): {cfg['stage1_acc']:.4f} | {p_str}", flush=True)

    stage2_results = []
    for cfg in stage2_configs:
        # Every Stage-2 configuration is trained from scratch with STAGE2_SEED
        random.seed(stage2_seed)
        np.random.seed(stage2_seed)
        torch.manual_seed(stage2_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(stage2_seed)

        p = cfg["params"]
        c_actor = MLPActor(state_dim=260, hidden_dim=256)
        c_critic = MLPCritic(state_dim=260, hidden_dim=256)
        c_agent = DDPGAgent(
            c_actor, c_critic,
            learning_rate=p["learning_rate"],
            gamma=p["gamma"],
            tau=p["tau"],
            noise_std=noise_std
        )

        print(f"\n  [Stage 2 Config {cfg['config_id']}/4] Training fresh DDPG for {stage2_steps:,} steps ({cfg['source']})...", flush=True)
        train_ddpg_loop(
            c_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=stage2_steps,
            batch_size=p["batch_size"],
            is_seq=False,
            name=f"Stage2-Cfg{cfg['config_id']}"
        )

        # Evaluate strictly on full 10,000 validation samples at threshold 0.50
        val_actions = c_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc_15k = float((val_preds == data["y_val"]).mean())

        cfg_entry = copy.deepcopy(cfg)
        cfg_entry["val_acc_15k"] = val_acc_15k
        cfg_entry["seed"] = stage2_seed
        cfg_entry["steps"] = stage2_steps
        stage2_results.append(cfg_entry)

        print(f"      -> 15,000-step Full Val Accuracy: {val_acc_15k:.4f} ({val_acc_15k * 100:.2f}%)", flush=True)

        # Memory cleanup after every candidate
        del c_agent, c_actor, c_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =================================================================
    # MODEL 7 FINAL SELECTION
    # =================================================================
    best_stage2 = max(stage2_results, key=lambda c: c["val_acc_15k"])
    best_params = best_stage2["params"]
    best_val_acc = best_stage2["val_acc_15k"]

    print(f"\n" + "=" * 70, flush=True)
    print(f"[MODEL 7 SELECTION COMPLETE]", flush=True)
    print(f"  Selected Configuration: Config {best_stage2['config_id']} ({best_stage2['source']})", flush=True)
    print(f"  Selected Hyperparameters: {best_params}", flush=True)
    print(f"  15,000-step Full Validation Accuracy: {best_val_acc:.4f}", flush=True)
    print(f"=" * 70, flush=True)

    # =================================================================
    # FINAL MODEL 7 TRAINING (1 completely fresh model, 15,000 steps, FINAL_SEED)
    # =================================================================
    print(f"\nTraining completely fresh final Model 7 with locked parameters (Final Seed: {final_seed})...", flush=True)
    random.seed(final_seed)
    np.random.seed(final_seed)
    torch.manual_seed(final_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(final_seed)

    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(
        final_actor, final_critic,
        learning_rate=best_params["learning_rate"],
        gamma=best_params["gamma"],
        tau=best_params["tau"],
        noise_std=noise_std
    )

    train_ddpg_loop(
        final_agent,
        data["X_train_scaled"],
        data["y_train"],
        timesteps=final_steps,
        batch_size=best_params["batch_size"],
        is_seq=False,
        name="DDPG+GRU-Final"
    )
    train_duration = (time.time() - start_time) / 60
    print(f"Final Model 7 training completed. Elapsed time: {train_duration:.2f} min", flush=True)

    # =================================================================
    # FINAL TEST (Evaluated once on untouched test set at threshold 0.50)
    # =================================================================
    print("Starting test evaluation on untouched test set...", flush=True)
    test_actions = final_agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)

    metrics = evaluate_model_performance(
        data["y_test"], test_preds, y_prob=test_actions, model_name="DDPG + GRU", action_values=test_actions
    )
    metrics["best_hyperparameters"] = best_params
    metrics["validation_fitness"] = float(best_val_acc)
    metrics["locked_threshold"] = 0.50
    metrics["tuning_history"] = tuner.trials
    metrics["stage1_history"] = tuner.trials
    metrics["stage2_results"] = stage2_results
    metrics["selected_stage2_config"] = best_stage2
    metrics["stage2_seed"] = stage2_seed
    metrics["final_seed"] = final_seed
    metrics["training_time_min"] = round(train_duration, 2)

    # Save dedicated Model 7 output files
    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    torch.save(final_agent.actor.state_dict(), "models/07_ddpg_gru_actor.pt")
    torch.save(final_agent.critic.state_dict(), "models/07_ddpg_gru_critic.pt")
    print("  [SAVED] Actor & Critic weights saved to models/07_ddpg_gru_actor.pt and models/07_ddpg_gru_critic.pt", flush=True)

    params_path = "output/07_ddpg_gru_params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_hyperparameters": best_params,
            "validation_fitness": float(best_val_acc),
            "locked_threshold": 0.50,
            "final_seed": final_seed,
            "stage2_seed": stage2_seed,
            "stage1_history": tuner.trials,
            "stage2_results": stage2_results,
            "selected_stage2_config": best_stage2,
            "tuning_history": tuner.trials,
        }, f, indent=2)
    print(f"  [SAVED] GRU tuning parameters saved to {params_path}", flush=True)

    results_path = "output/07_ddpg_gru_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        res_to_save = {
            "Model": "DDPG + GRU",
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
            "Confusion Matrix": metrics["Confusion Matrix"].tolist() if hasattr(metrics["Confusion Matrix"], "tolist") else metrics["Confusion Matrix"],
            "Actual Distribution": metrics.get("Actual Distribution", {}),
            "Predicted Distribution": metrics.get("Predicted Distribution", {}),
            "Action Stats": metrics.get("Action Stats", {}),
            "Continuous Prediction Stats": metrics.get("Continuous Prediction Stats", {}),
            "training_time_min": metrics["training_time_min"],
            "best_hyperparameters": best_params,
            "validation_fitness": float(best_val_acc),
            "stage2_seed": stage2_seed,
            "final_seed": final_seed,
            "locked_threshold": 0.50,
            "stage2_results": stage2_results,
            "selected_stage2_config": best_stage2,
        }
        json.dump(res_to_save, f, indent=2)
    print(f"  [SAVED] Model 7 evaluation results saved to {results_path}", flush=True)

    print("DDPG + GRU evaluation completed.", flush=True)
    return final_agent, metrics


def train_and_eval_ddpg_gru_eo(
    data,
    gru_init_candidates=None,
    gru_guided_count=6,
    eo_pop=5,
    eo_iter=2,
    candidate_steps=4000,
    final_steps=15000,
    candidate_seed_base=8100,
    eo_seed_base=8200,
    final_seed=8008,
    noise_std=0.152,
):
    """
    Model 8: DDPG + GRU + EO
    Two-Stage Hyperparameter Optimization:
      Stage 1: External GRU Meta-Learning Tuner proposes high-performing DDPG hyperparameters.
      Stage 2: External Equilibrium Optimizer (EO) refines the best GRU configuration.
      Final: One completely fresh DDPG model trained from scratch with optimal hyperparameters.
    Predictor: Pure Model 3 MLPActor & MLPCritic (state_dim=260, 0 GRU modules in policy).
    """
    print("\n" + "=" * 80, flush=True)
    print("MODEL 8: DDPG + GRU + EO (TWO-STAGE EXTERNAL META-OPTIMIZATION)", flush=True)
    print("=" * 80, flush=True)
    start_time = time.time()

    # -----------------------------------------------------------------
    # STAGE 1: GRU META-LEARNING HYPERPARAMETER TUNING
    # -----------------------------------------------------------------
    print("\n[STAGE 1: GRU TUNING] Evaluating candidate population (4,000 steps each)...", flush=True)
    tuner = DDPGGRUHyperparameterTuner(seed=final_seed)

    if gru_init_candidates is None:
        gru_init_candidates = [
            {"learning_rate": 0.00030, "batch_size": 128, "gamma": 0.950, "tau": 0.0050},  # 1. Baseline reference
            {"learning_rate": 0.00010, "batch_size": 64,  "gamma": 0.900, "tau": 0.0010},  # 2. Conservative / small batch
            {"learning_rate": 0.00100, "batch_size": 256, "gamma": 0.999, "tau": 0.0100},  # 3. High capacity / large batch
            {"learning_rate": 0.00015, "batch_size": 192, "gamma": 0.920, "tau": 0.0030},  # 4. Moderate discount
            {"learning_rate": 0.00060, "batch_size": 96,  "gamma": 0.975, "tau": 0.0070},  # 5. Higher LR & tau
            {"learning_rate": 0.00045, "batch_size": 224, "gamma": 0.940, "tau": 0.0090},  # 6. Balanced broad
        ]

    # Evaluate initial diverse population
    for idx, params in enumerate(gru_init_candidates, start=1):
        cand_seed = candidate_seed_base + idx
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cand_seed)

        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(
            cand_actor, cand_critic,
            learning_rate=params["learning_rate"],
            gamma=params["gamma"],
            tau=params["tau"],
            noise_std=noise_std
        )

        train_ddpg_loop(
            cand_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=candidate_steps,
            batch_size=params["batch_size"],
            is_seq=False,
            name=f"Stage1-Init-{idx}"
        )
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(params, val_acc=val_acc, trial_type="Initial")
        print(f"  [Stage 1 GRU Cand {idx:2d}/{len(gru_init_candidates) + gru_guided_count}] Val Acc: {val_acc:.4f} | {params}", flush=True)

        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Evaluate GRU-guided candidates
    for it in range(1, gru_guided_count + 1):
        tuner.train_controller_on_history(epochs=25)
        exploration_noise = max(0.04, 0.10 / (1 + 0.15 * it))
        proposed_params = tuner.propose_candidate(exploration_noise=exploration_noise)

        trial_id = len(gru_init_candidates) + it
        cand_seed = candidate_seed_base + trial_id
        random.seed(cand_seed)
        np.random.seed(cand_seed)
        torch.manual_seed(cand_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cand_seed)

        cand_actor = MLPActor(state_dim=260, hidden_dim=256)
        cand_critic = MLPCritic(state_dim=260, hidden_dim=256)
        cand_agent = DDPGAgent(
            cand_actor, cand_critic,
            learning_rate=proposed_params["learning_rate"],
            gamma=proposed_params["gamma"],
            tau=proposed_params["tau"],
            noise_std=noise_std
        )

        train_ddpg_loop(
            cand_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=candidate_steps,
            batch_size=proposed_params["batch_size"],
            is_seq=False,
            name=f"Stage1-GRU-{it}"
        )
        val_actions = cand_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        val_acc = float((val_preds == data["y_val"]).mean())

        tuner.record_trial(proposed_params, val_acc=val_acc, trial_type="GRU-Guided")
        print(f"  [Stage 1 GRU Cand {trial_id:2d}/{len(gru_init_candidates) + gru_guided_count}] Val Acc: {val_acc:.4f} | {proposed_params}", flush=True)

        del cand_agent, cand_actor, cand_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Select best candidate from Stage 1
    best_gru_trial = max(tuner.trials, key=lambda t: t["score"])
    best_gru_params = best_gru_trial["params"]
    best_gru_fitness = best_gru_trial["score"]
    print(f"\n[STAGE 1 RESULT] Best GRU Candidate: Trial {best_gru_trial['trial_id']} ({best_gru_trial['trial_type']})", flush=True)
    print(f"  Parameters: {best_gru_params}", flush=True)
    print(f"  Validation Accuracy: {best_gru_fitness:.4f}", flush=True)

    # -----------------------------------------------------------------
    # STAGE 2: EQUILIBRIUM OPTIMIZER (EO) HYPERPARAMETER REFINEMENT
    # -----------------------------------------------------------------
    print("\n[STAGE 2: EO REFINEMENT] Initializing EO centered on best GRU candidate...", flush=True)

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
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        c_actor = MLPActor(state_dim=260, hidden_dim=256)
        c_critic = MLPCritic(state_dim=260, hidden_dim=256)
        c_agent = DDPGAgent(
            c_actor, c_critic,
            learning_rate=params["learning_rate"],
            gamma=params["gamma"],
            tau=params["tau"],
            noise_std=noise_std
        )

        train_ddpg_loop(
            c_agent,
            data["X_train_scaled"],
            data["y_train"],
            timesteps=candidate_steps,
            batch_size=params["batch_size"],
            is_seq=False,
            name="Stage2-EO-Cand"
        )
        val_actions = c_agent.predict_all(data["X_val_scaled"])
        val_preds = (val_actions >= 0.50).astype(int)
        fit = float((val_preds == data["y_val"]).mean())

        del c_agent, c_actor, c_critic, val_actions, val_preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return fit

    eo = EquilibriumOptimizer(
        eval_fn=eval_eo_candidate,
        param_bounds=eo_param_bounds,
        param_types=eo_param_types,
        pop_size=eo_pop,
        max_iter=eo_iter,
        seed=eo_seed_base,
        maximize=True,
    )

    # Encode best GRU candidate for EO initialization
    init_cand_eo = {
        "learning_rate": float(np.log(best_gru_params["learning_rate"])),
        "gamma": float(best_gru_params["gamma"]),
        "tau": float(best_gru_params["tau"]),
        "batch_size": int(best_gru_params["batch_size"]),
    }
    best_eo_params, best_eo_fitness, eo_history = eo.optimize(initial_candidate=init_cand_eo)

    print(f"\n[STAGE 2 RESULT] EO Refinement Complete:", flush=True)
    print(f"  Refined Parameters: {best_eo_params}", flush=True)
    print(f"  Validation Fitness : {best_eo_fitness:.4f}", flush=True)

    # -----------------------------------------------------------------
    # FINAL MODEL 8 TRAINING (1 completely fresh DDPG model, 15,000 steps)
    # -----------------------------------------------------------------
    print(f"\n[FINAL TRAINING] Training fresh Model 8 DDPG with FINAL_SEED = {final_seed} for {final_steps:,} steps...", flush=True)
    random.seed(final_seed)
    np.random.seed(final_seed)
    torch.manual_seed(final_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(final_seed)

    final_actor = MLPActor(state_dim=260, hidden_dim=256)
    final_critic = MLPCritic(state_dim=260, hidden_dim=256)
    final_agent = DDPGAgent(
        final_actor, final_critic,
        learning_rate=best_eo_params["learning_rate"],
        gamma=best_eo_params["gamma"],
        tau=best_eo_params["tau"],
        noise_std=noise_std
    )

    train_ddpg_loop(
        final_agent,
        data["X_train_scaled"],
        data["y_train"],
        timesteps=final_steps,
        batch_size=best_eo_params["batch_size"],
        is_seq=False,
        name="Final-Model8"
    )
    train_duration = (time.time() - start_time) / 60
    print(f"Final Model 8 training complete. Total elapsed time: {train_duration:.2f} min", flush=True)

    # -----------------------------------------------------------------
    # FINAL TEST (Evaluated once on untouched test set at threshold 0.50)
    # -----------------------------------------------------------------
    print("\n[FINAL TEST] Evaluating untouched test set (10,000 samples at threshold 0.50)...", flush=True)
    test_actions = final_agent.predict_all(data["X_test_scaled"])
    test_preds = (test_actions >= 0.50).astype(int)

    metrics = evaluate_model_performance(
        data["y_test"], test_preds, y_prob=test_actions, model_name="DDPG + GRU + EO", action_values=test_actions
    )
    metrics["best_hyperparameters"] = best_eo_params
    metrics["validation_fitness"] = float(best_eo_fitness)
    metrics["locked_threshold"] = 0.50
    metrics["final_seed"] = final_seed
    metrics["training_time_min"] = round(train_duration, 2)
    metrics["gru_tuning_history"] = tuner.trials
    metrics["selected_gru_candidate"] = best_gru_trial
    metrics["eo_history"] = eo_history
    metrics["eo_all_evaluations"] = eo.all_evaluations

    # Save dedicated Model 8 files
    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    torch.save(final_agent.actor.state_dict(), "models/08_ddpg_gru_eo_actor.pt")
    torch.save(final_agent.critic.state_dict(), "models/08_ddpg_gru_eo_critic.pt")
    print("  [SAVED] Actor weights -> models/08_ddpg_gru_eo_actor.pt", flush=True)
    print("  [SAVED] Critic weights -> models/08_ddpg_gru_eo_critic.pt", flush=True)

    params_path = "output/08_ddpg_gru_eo_params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_hyperparameters": best_eo_params,
            "validation_fitness": float(best_eo_fitness),
            "locked_threshold": 0.50,
            "final_seed": final_seed,
            "candidate_seed_base": candidate_seed_base,
            "eo_seed_base": eo_seed_base,
            "stage1_best_gru_candidate": best_gru_trial,
            "stage1_gru_history": tuner.trials,
            "stage2_eo_history": eo_history,
            "stage2_eo_evaluations": eo.all_evaluations,
        }, f, indent=2)
    print(f"  [SAVED] Parameters and history -> {params_path}", flush=True)

    results_path = "output/08_ddpg_gru_eo_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        res_to_save = {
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
            "Confusion Matrix": metrics["Confusion Matrix"].tolist() if hasattr(metrics["Confusion Matrix"], "tolist") else metrics["Confusion Matrix"],
            "Actual Distribution": metrics.get("Actual Distribution", {}),
            "Predicted Distribution": metrics.get("Predicted Distribution", {}),
            "Action Stats": metrics.get("Action Stats", {}),
            "training_time_min": metrics["training_time_min"],
            "best_hyperparameters": best_eo_params,
            "validation_fitness": float(best_eo_fitness),
            "final_seed": final_seed,
            "locked_threshold": 0.50,
        }
        json.dump(res_to_save, f, indent=2)
    print(f"  [SAVED] Test results -> {results_path}", flush=True)

    print("Model 8 (DDPG + GRU + EO) execution complete.", flush=True)
    return final_agent, metrics


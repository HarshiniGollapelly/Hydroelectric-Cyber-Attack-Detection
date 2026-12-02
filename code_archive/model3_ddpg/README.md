# Model 3: Deep Deterministic Policy Gradient (DDPG) Baseline

## Overview
Model 3 is the official tabular reinforcement learning cybersecurity intrusion detection benchmark. It establishes the baseline RL performance against which metaheuristic optimization (Model 4: DDPG + EO) and meta-learning hyperparameter tuning (Model 7: DDPG + GRU) are evaluated.

## Architecture Specifications
- **State / Observation Space**: `(260,)` point-in-time scaled feature vector (tabular representation, no sequential windows).
- **Actor Network**:
  - `Linear(260 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 1) -> Sigmoid`
  - Continuous action $a \in [0.0, 1.0]$ ($a \to 0$ indicates Normal, $a \to 1$ indicates Attack).
- **Critic Network**:
  - Input: State (260) + Action (1) = 261
  - `Linear(261 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 1)` (scalar Q-value)
- **Decision Threshold**: Strictly fixed at $\tau = 0.50$ ($a < 0.50 \implies$ Normal, $a \ge 0.50 \implies$ Attack).
- **Reward Function**: $r = 1.0 - 4.0 \times (a - y)^2 + (+1.0 \text{ if } \hat{y} == y \text{ else } -1.0)$.

## Hyperparameters
- Learning Rate: `0.0003` (Adam optimizer for both Actor and Critic)
- Batch Size: `128`
- Discount Factor ($\gamma$): `0.95`
- Soft Target Update ($\tau$): `0.005`
- Replay Buffer Capacity: `40,000`
- Warm-up Steps: `1,000`
- Exploration Noise: Gaussian $\sigma = 0.152$ during training, deterministic ($\sigma = 0$) during evaluation.
- Training Steps: `15,000` environment steps
- Random Seed: `42`

## Official Benchmark Results
- **Accuracy**: `0.6088` (60.88%)
- **Precision**: `0.5298`
- **Recall**: `0.5779`
- **F1 Score**: `0.5528`
- **Specificity**: `0.6310`
- **MCC**: `0.2069`
- **ROC-AUC**: `0.6743` (continuous actions)
- **Confusion Matrix**: TN=3,670, FP=2,146, FN=1,766, TP=2,418

## Key File Locations
- Standalone runnable script: `code_archive/model3_ddpg/run_model3_standalone.py`
- Main source implementation: `src/ddpg_models.py` (`train_and_eval_ddpg`)
- Saved actor weights: `models/03_ddpg_actor.pt`
- Saved critic weights: `models/03_ddpg_critic.pt`
- Dedicated notebook: `notebooks/04_DDPG_BASELINE.ipynb`
- Benchmark results entry: `output/intermediate_results.json` (`"DDPG"`) and `output/final_model_comparison.csv` (Row 4)

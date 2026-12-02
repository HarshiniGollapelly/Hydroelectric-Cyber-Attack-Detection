# Model 4: DDPG + Equilibrium Optimizer (EO)

## Overview
Model 4 optimizes the hyperparameters of the official Model 3 DDPG baseline using the Equilibrium Optimizer (EO) physics-inspired metaheuristic algorithm (Faramarzi et al., 2020). The classification model strictly maintains the identical tabular MLP Actor and Critic architectures as Model 3.

## Methodology & Architectural Rules
- **Classification Model**: Strictly `MLPActor` and `MLPCritic` (state dimension = 260, tabular input).
- **EO Optimizer Role**: EO is strictly an external hyperparameter optimizer. It does not alter the Actor or Critic architectures.
- **Search Space**:
  - `learning_rate`: `[0.0001, 0.001]` (log scale)
  - `batch_size`: `[64, 256]` (integer)
  - `gamma`: `[0.90, 0.999]` (continuous float)
  - `tau`: `[0.001, 0.01]` (continuous float)
- **Candidate Evaluation Budget**:
  - Population size: `5`
  - Iterations: `2`
  - Candidate steps: `4,000` environment steps
  - Fitness function: Validation accuracy on all 10,000 validation samples at fixed threshold $\tau = 0.50$.
- **Test Isolation**: Test set (rows 90,000 to 100,000) was completely untouched during EO search.

## Locked Best Hyperparameters
- `learning_rate`: `0.000136033`
- `gamma`: `0.944588`
- `tau`: `0.004337`
- `batch_size`: `242`
- `validation_fitness`: `0.5515` (55.15% validation accuracy)

## Final Training Configuration
- Training Budget: `15,000` steps on training data only (rows 0 to 80,000).
- Random Seed: `42`
- Decision Threshold: Strictly fixed at $\tau = 0.50$.

## Official Verified Benchmark Results
- **Accuracy**: `0.5988` (59.88%)
- **Precision**: `0.5146`
- **Recall**: `0.7251`
- **F1 Score**: `0.6020`
- **Specificity**: `0.5079`
- **MCC**: `0.2337`
- **ROC-AUC**: `0.6916` (continuous action values)
- **Confusion Matrix**: TN=2,954, FP=2,862, FN=1,150, TP=3,034

## Key File Locations
- Standalone runnable script: `code_archive/model4_ddpg_eo/run_model4_standalone.py`
- Main source implementation: `src/ddpg_models.py` (`train_and_eval_ddpg_eo`), `src/eo_optimizer.py`
- Official execution script: `scripts/run_model4_deterministic.py`
- Verification script: `scripts/verify_reproducibility.py` & `scripts/verify_model4_checks.py`
- Saved actor weights: `models/04_ddpg_eo_actor.pt`
- Saved critic weights: `models/04_ddpg_eo_critic.pt`
- EO parameters & candidate evaluations: `output/04_ddpg_eo_params.json`
- Dedicated notebooks: `notebooks/05_DDPG_EO.ipynb` & `notebooks/05_DDPG_EO_IMPROVES.ipynb`
- Benchmark results entry: `output/intermediate_results.json` (`"DDPG + EO"`) and `output/final_model_comparison.csv` (Row 5)

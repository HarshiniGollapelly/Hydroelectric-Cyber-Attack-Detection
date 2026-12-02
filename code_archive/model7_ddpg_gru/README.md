# Model 7: DDPG + GRU (External GRU Hyperparameter Tuner)

## Overview
Model 7 uses a Gated Recurrent Unit (GRU) neural network purely as an external meta-learning hyperparameter tuner to discover optimal hyperparameters for the official Model 3 DDPG baseline.

## Semantic & Architectural Integrity
- **Prediction Model**: Strictly the official Model 3 DDPG architecture (`MLPActor` + `MLPCritic`).
- **Observation Space**: `(260,)` point-in-time scaled tabular feature vector.
- **Zero Recurrence in Policy**: GRU is strictly prohibited inside the Actor, Critic, or final prediction network. Zero GRU layers exist in the saved model weights.
- **Decision Threshold**: Strictly fixed at $\tau = 0.50$ ($a < 0.50 \implies$ Normal, $a \ge 0.50 \implies$ Attack).

## GRU Controller Network
- Input: `(3, 5)` representing a temporal history sequence of 3 previous trials with 5 features:
  1. Normalized `learning_rate` (log scale)
  2. Normalized `batch_size`
  3. Normalized `gamma`
  4. Normalized `tau`
  5. Validation accuracy
- Controller layers: `Input(3, 5) -> GRU(32) -> Dense(32, ReLU) -> Dense(4, Sigmoid)`
- Output: 4 continuous values in $[0, 1]$ denormalized to parameter bounds:
  - `learning_rate`: `[0.0001, 0.001]` (log scale)
  - `batch_size`: `[64, 256]` (integer)
  - `gamma`: `[0.90, 0.999]` (continuous float)
  - `tau`: `[0.001, 0.01]` (continuous float)

## Methodological Correction: Two-Stage Tuning Budget Protocol
To eliminate the hyperparameter tuning budget mismatch present in previous runs (where candidates were screened at 4,000 steps but final model trained at 15,000 steps):
1. **Stage 1 (Screening)**:
   - 12 candidates evaluated: 6 diverse initial candidates + 6 GRU-guided proposed candidates.
   - Training budget: 4,000 environment steps each.
   - Candidate seeds: Deterministic sequential seeds `7101` to `7112`.
   - Fitness metric: Validation accuracy evaluated across all 10,000 validation samples at $\tau = 0.50$.
   - Test data remains untouched.
2. **Stage 2 (Full-Budget Re-Evaluation)**:
   - Candidates evaluated: Exactly 4 configurations consisting of the **Top 3 Stage-1 candidates** PLUS the **DDPG baseline configuration** (`lr=0.0003, bs=128, gamma=0.95, tau=0.005`).
   - Training budget: **15,000 environment steps each** (trained completely fresh from scratch).
   - Seed: Common deterministic seed `STAGE2_SEED = 7200` for strictly controlled comparison.
   - Fitness metric: Validation accuracy evaluated across all 10,000 validation samples at $\tau = 0.50$.
3. **Model 7 Final Selection**:
   - The configuration with the highest 15,000-step validation accuracy among the four Stage-2 configurations is selected.
4. **Final Training**:
   - One fresh DDPG model trained for 15,000 steps using `FINAL_SEED = 7007` with the selected hyperparameters on training data only.
5. **Final Evaluation**:
   - Evaluated exactly once on the 10,000 untouched test samples at threshold $\tau = 0.50$.
   - ROC-AUC calculated on continuous action values.

## Key File Locations
- Standalone runnable script: `code_archive/model7_ddpg_gru/run_model7_standalone.py`
- Main source implementation: `src/ddpg_models.py` (`train_and_eval_ddpg_gru`), `src/gru_tuner.py` (`DDPGGRUHyperparameterTuner`)
- Official execution script: `scripts/run_model7_deterministic.py`
- Pre-flight verification suite: `tests/test_model7_20_checks.py`
- Saved actor weights: `models/07_ddpg_gru_actor.pt`
- Saved critic weights: `models/07_ddpg_gru_critic.pt`
- Tuning parameters & candidate evaluations: `output/07_ddpg_gru_params.json`
- Test results JSON: `output/07_ddpg_gru_results.json`
- Comprehensive text report: `output/07_ddpg_gru_report.txt`
- Dedicated notebook: `notebooks/08_DDPG_GRU_AND_FINAL_COMPARISON.ipynb`

## Official Verified Benchmark Results (Corrected Run)
- **Selected Hyperparameters**:
  - `learning_rate`: `0.000261405`
  - `batch_size`: `195`
  - `gamma`: `0.9371`
  - `tau`: `0.00191`
  - `validation_fitness`: `0.6009` (15k-step validation accuracy)
- **Official Test Metrics**:
  - **Accuracy**: `0.6278` (62.78%)
  - **Precision**: `0.5677`
  - **Recall**: `0.4632`
  - **F1 Score**: `0.5101`
  - **Specificity**: `0.7462`
  - **MCC**: `0.2179`
  - **ROC-AUC**: `0.6635` (continuous action values)
  - **Confusion Matrix**: TN=4,340, FP=1,476, FN=2,246, TP=1,938


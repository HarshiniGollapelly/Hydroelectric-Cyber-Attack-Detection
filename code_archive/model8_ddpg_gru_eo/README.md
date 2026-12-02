# Model 8: DDPG + GRU + EO (Deep Deterministic Policy Gradient with External GRU & Equilibrium Optimization)

## Overview & Architecture

**Model 8 (DDPG + GRU + EO)** is an advanced reinforcement learning intrusion detection system that pairs the official **Model 3 DDPG Baseline** architecture with a **Two-Stage External Metaheuristic Hyperparameter Optimization Pipeline**:
1. **Stage 1 (Global Exploration)**: External Recurrent GRU Meta-Learning Controller (`DDPGGRUHyperparameterTuner`).
2. **Stage 2 (Local Refinement)**: External Equilibrium Optimizer (`EquilibriumOptimizer`, Faramarzi et al., 2020).

### Core Architectural Invariant — Pure Model 3 DDPG Baseline
The prediction model strictly adheres to the official tabular Model 3 DDPG baseline architecture:
- **Observation Space**: Point-in-time scaled feature vector of dimension `(260,)` from `cleaned_dataset.csv`. Zero sequential or temporal windowing is used in the classifier.
- **Actor Network (`MLPActor`)**:
  - `Linear(260 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 1) -> Sigmoid` $\implies$ continuous action $a \in [0.0, 1.0]$.
- **Critic Network (`MLPCritic`)**:
  - State (260) + Action (1) concatenated into dimension `261`.
  - `Linear(261 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 256) -> LayerNorm(256) -> ReLU`
  - `Linear(256 -> 1)` $\implies$ scalar state-action value $Q(s, a)$.
- **Recurrent Modules Count**: **Exactly 0 GRU layers exist inside the Actor or Critic**. The GRU exists solely as an external meta-optimizer proposing hyperparameter candidates.

---

## Two-Stage Meta-Learning Optimization Pipeline

```mermaid
flowchart TD
    A[Tabular Dataset: 100,000 samples x 260 features] --> B[Train: rows 0:80,000]
    A --> C[Validation: rows 80,000:90,000]
    A --> D[Test: rows 90,000:100,000 Isolated]

    subgraph Stage 1: External GRU Meta-Learning Tuner
        E[Diverse Initial Population: 6 candidates] --> F[Train 4,000 steps each on Train Set]
        F --> G[Evaluate on full 10,000 Validation samples at tau=0.50]
        G --> H[Train GRU Controller on trial history]
        H --> I[GRU Proposes 6 Guided Candidates]
        I --> J[Train 4,000 steps each on Train Set]
        J --> K[Evaluate on full 10,000 Validation samples at tau=0.50]
        K --> L[Select Best GRU Candidate]
    end

    subgraph Stage 2: External Equilibrium Optimizer (EO)
        L --> M[Initialize EO Population: Best GRU is C_eq1]
        M --> N[EO Concentration Updates & Elite Preservation]
        N --> O[Evaluate EO Candidates: 4,000 steps on Val Set at tau=0.50]
        O --> P[Select Optimal Hyperparameters]
    end

    subgraph Final Training & Testing
        P --> Q[Train 1 Fresh Model 3 DDPG from Scratch: 15,000 steps with FINAL_SEED=8008]
        Q --> R[Single Evaluation on Untouched Test Set at tau=0.50]
        R --> S[Generate Official 7 Metrics + Confusion Matrix]
    end
```

### Search Space Bounds
All hyperparameters are bounded within rigorous theoretical ranges:
| Hyperparameter | Type | Search Range | Description |
| :--- | :--- | :--- | :--- |
| `learning_rate` | Log-float | $[0.0001, 0.001]$ | Actor & Critic Adam learning rate |
| `batch_size` | Integer | $[64, 256]$ | Experience replay sampling mini-batch size |
| `gamma` | Float | $[0.90, 0.999]$ | RL future reward discount factor |
| `tau` | Float | $[0.001, 0.01]$ | Target network soft-update Polyak tracking rate |

### Deterministic Seed Architecture
To guarantee absolute scientific reproducibility without cross-model contamination:
- **Stage 1 (GRU Screening)**: `candidate_seed_base = 8100` (candidates use seeds `8101` through `8112`).
- **Stage 2 (EO Optimization)**: `eo_seed_base = 8200`.
- **Final Model 8 Training**: Dedicated deterministic seed `final_seed = 8008`.

---

## Validation & Testing Protocol
- **Screening Budget**: 4,000 steps per candidate during Stage 1 and Stage 2.
- **Validation Evaluation**: All candidate fitness evaluations are performed strictly on the **entire 10,000-row validation partition** (`rows 80,000:90,000`).
- **Classification Threshold**: Strictly fixed at $\tau = 0.50$. Continuous raw action values in $[0.0, 1.0]$ are used directly for `ROC-AUC`.
- **Test Set Isolation**: The test partition (`rows 90,000:100,000`) is never touched during tuning or training; it is evaluated exactly once by the final trained model.

---

## File Catalog

1. **`code_archive/model8_ddpg_gru_eo/run_model8_standalone.py`**:
   - 100% self-contained Python script implementing the entire Model 8 pipeline from scratch.
2. **`scripts/run_model8_deterministic.py`**:
   - Canonical pipeline driver script that verifies pre-run invariants, runs `train_and_eval_ddpg_gru_eo`, validates post-run invariants (0 GRU modules, weights verification), and writes detailed reports.
3. **`notebooks/09_DDPG_GRU_EO_FINAL_CODE.ipynb`**:
   - Complete 22-cell Jupyter notebook (20 code cells + 2 markdown cells) preserving the complete working code without placeholders or shortcuts.
4. **`models/`**:
   - `08_ddpg_gru_eo_actor.pt`: Final trained PyTorch actor state dictionary.
   - `08_ddpg_gru_eo_critic.pt`: Final trained PyTorch critic state dictionary.
5. **`output/`**:
   - `08_ddpg_gru_eo_params.json`: Tuning histories, candidate evaluations, and optimal hyperparameters.
   - `08_ddpg_gru_eo_results.json`: Official 7 benchmark test metrics and confusion matrix.
   - `08_ddpg_gru_eo_report.txt`: Complete human-readable summary report.

"""
update_model7_notebook.py - Updates notebooks/08_DDPG_GRU_AND_FINAL_COMPARISON.ipynb
so that it accurately documents Model 7 as an External GRU Hyperparameter Tuner
applied to the official Model 3 DDPG baseline with two-stage budget correction.
"""

import json
import os

nb_path = "notebooks/08_DDPG_GRU_AND_FINAL_COMPARISON.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# 1. Update Cell 0 markdown description
cell_0_src = "".join(nb["cells"][0]["source"])
cell_0_src = cell_0_src.replace(
    "- **Model 7: DDPG + GRU** (Continuous Reinforcement Learning with Recurrent GRU Actor-Critic)",
    "- **Model 7: DDPG + GRU** (External GRU Meta-Learning Hyperparameter Tuner -> Official Model 3 DDPG Baseline)"
)
nb["cells"][0]["source"] = [line + "\n" for line in cell_0_src.splitlines()]

# 2. Update Cell 1 imports
cell_1_src = "".join(nb["cells"][1]["source"])
cell_1_src = cell_1_src.replace(
    "from src.ddpg_models import (\n    GRUActor, GRUCritic, DDPGAgent,\n    train_and_eval_ddpg_gru, train_and_eval_ddpg_gru_eo\n)",
    "from src.ddpg_models import (\n    MLPActor, MLPCritic, DDPGAgent,\n    train_and_eval_ddpg_gru, train_and_eval_ddpg_gru_eo\n)"
)
nb["cells"][1]["source"] = [line + "\n" for line in cell_1_src.splitlines()]

# 3. Update Cell 3 Model 7 definition and call
new_cell_3_lines = [
    "# ============================================================\n",
    "# CELL 3 — MODEL 7: DDPG + GRU (TWO-STAGE HYPERPARAMETER TUNING)\n",
    "# ============================================================\n",
    "# Methodology:\n",
    "# - Official Model 3 DDPG baseline architecture is strictly reused:\n",
    "#     Actor : Linear(260 -> 256) -> LN -> ReLU -> Linear(256 -> 256) -> LN -> ReLU -> Linear(256 -> 1) -> Sigmoid\n",
    "#     Critic: Linear(261 -> 256) -> LN -> ReLU -> Linear(256 -> 256) -> LN -> ReLU -> Linear(256 -> 1)\n",
    "# - GRU is ONLY an external hyperparameter tuner for (learning_rate, batch_size, gamma, tau)\n",
    "# - GRU is NOT inside the Actor, Critic, or final prediction model (zero recurrent layers)\n",
    "# - Input: 2D tabular feature vector (260,) from X_train_scaled, X_val_scaled, X_test_scaled\n",
    "# - Stage 1: 12 candidates screened for 4,000 steps each on full 10,000 validation samples\n",
    "# - Stage 2: Top 3 Stage-1 candidates + Baseline evaluated from scratch for 15,000 steps (Seed 7200)\n",
    "# - Final Training: Fresh DDPG trained for 15,000 steps with FINAL_SEED = 7007\n",
    "# - Untouched test set evaluated once after final DDPG model training at fixed threshold 0.50\n",
    "\n",
    "agent_7, metrics_7 = train_and_eval_ddpg_gru(\n",
    "    data,\n",
    "    n_initial=6,\n",
    "    n_gru=6,\n",
    "    candidate_steps=4000,\n",
    "    stage2_steps=15000,\n",
    "    final_steps=15000,\n",
    "    noise_std=0.152,\n",
    "    candidate_seed_base=7100,\n",
    "    stage2_seed=7200,\n",
    "    final_seed=7007\n",
    ")\n",
    "print_evaluation_summary(metrics_7)\n"
]
nb["cells"][3]["source"] = new_cell_3_lines
nb["cells"][3]["outputs"] = []
nb["cells"][3]["execution_count"] = None

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[SUCCESS] Notebook 08 updated successfully.")

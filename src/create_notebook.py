"""
create_notebook.py - Generates notebooks/08_DDPG_GRU_AND_FINAL_COMPARISON.ipynb.
"""

import json
import os

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# NOTEBOOK 08: DDPG + GRU, DDPG + GRU + EO & FINAL 8-MODEL COMPARISON\n",
                "\n",
                "This notebook implements and documents the missing models:\n",
                "- **Model 7: DDPG + GRU** (Continuous Reinforcement Learning with Recurrent GRU Actor-Critic)\n",
                "- **Model 8: DDPG + GRU + EO** (Equilibrium Optimizer Hyperparameter Optimization for DDPG + GRU)\n",
                "\n",
                "It loads the unified dataset, evaluates all 8 models on the **identical untouched test set**, and displays the **7 required metrics**:\n",
                "1. Accuracy\n",
                "2. Precision\n",
                "3. Recall\n",
                "4. F1 Score\n",
                "5. Specificity\n",
                "6. MCC\n",
                "7. ROC-AUC\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ============================================================\n",
                "# CELL 1 — IMPORTS AND ENVIRONMENT SETUP\n",
                "# ============================================================\n",
                "import os\n",
                "import sys\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import torch\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "# Add project root to path\n",
                "sys.path.insert(0, os.path.abspath('..'))\n",
                "\n",
                "from src.dataset import get_unified_split_data\n",
                "from src.metrics import evaluate_model_performance, print_evaluation_summary\n",
                "from src.ddpg_models import (\n",
                "    GRUActor, GRUCritic, DDPGAgent,\n",
                "    train_and_eval_ddpg_gru, train_and_eval_ddpg_gru_eo\n",
                ")\n",
                "\n",
                "print('Python  :', sys.version.split()[0])\n",
                "print('PyTorch :', torch.__version__)\n",
                "print('Setup complete.')\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ============================================================\n",
                "# CELL 2 — LOAD UNIFIED DATASET (80% TRAIN / 10% VAL / 10% TEST)\n",
                "# ============================================================\n",
                "data = get_unified_split_data('../data/processed/cleaned_dataset.csv')\n",
                "\n",
                "print('Train tabular shape :', data['X_train_scaled'].shape)\n",
                "print('Val tabular shape   :', data['X_val_scaled'].shape)\n",
                "print('Test tabular shape  :', data['X_test_scaled'].shape)\n",
                "print('Train sequence shape:', data['X_train_seq'].shape)\n",
                "print('Val sequence shape  :', data['X_val_seq'].shape)\n",
                "print('Test sequence shape :', data['X_test_seq'].shape)\n",
                "print('\\nTest ground truth class distribution:', np.bincount(data['y_test']))\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ============================================================\n",
                "# CELL 3 — MODEL 7: DDPG + GRU (RECURRENT ACTOR-CRITIC)\n",
                "# ============================================================\n",
                "# State  : Sequence of 10 scaled cybersecurity feature observations (10, 260)\n",
                "# Action : Continuous scalar in [0.0, 1.0]\n",
                "# Reward : 1.0 - 4(a - y)^2 + accuracy_bonus\n",
                "# Actor  : GRU layer (64 units) -> Dense(64, ReLU) -> Dense(1, Sigmoid)\n",
                "# Critic : State via GRU + Action -> Dense(64, ReLU) -> Dense(1, Linear)\n",
                "\n",
                "agent_7, metrics_7 = train_and_eval_ddpg_gru(\n",
                "    data, timesteps=15000, batch_size=128, lr=0.0003, gamma=0.95, tau=0.005, gru_units=64\n",
                ")\n",
                "print_evaluation_summary(metrics_7)\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ============================================================\n",
                "# CELL 4 — MODEL 8: DDPG + GRU + EO (EQUILIBRIUM OPTIMIZER)\n",
                "# ============================================================\n",
                "# EO optimizes: gru_units, learning_rate, gamma, tau, batch_size\n",
                "# Evaluates candidates strictly on Training & Validation data (NEVER test set)\n",
                "# Locks best parameters and evaluates final model on untouched test set.\n",
                "\n",
                "agent_8, metrics_8 = train_and_eval_ddpg_gru_eo(\n",
                "    data, eo_pop=4, eo_iter=2, candidate_steps=4000, final_steps=15000\n",
                ")\n",
                "print_evaluation_summary(metrics_8)\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ============================================================\n",
                "# CELL 5 — FINAL 8-MODEL COMPARISON TABLE\n",
                "# ============================================================\n",
                "csv_path = '../output/final_model_comparison.csv'\n",
                "if os.path.exists(csv_path):\n",
                "    df_final = pd.read_csv(csv_path)\n",
                "    print('FINAL COMPARISON TABLE (UNTOUCHED TEST SET):')\n",
                "    display(df_final)\n",
                "else:\n",
                "    print('Final comparison table not generated yet. Run run_all_models.py first.')\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ============================================================\n",
                "# CELL 6 — VISUALIZATIONS AND ARTIFACTS\n",
                "# ============================================================\n",
                "from IPython.display import Image, display\n",
                "\n",
                "figures = [\n",
                "    ('Confusion Matrices (All 8 Models)', '../output/confusion_matrices.png'),\n",
                "    ('ROC Curves (All 8 Models)', '../output/roc_curves.png'),\n",
                "    ('Training Trajectories (Recurrent Models)', '../output/training_curves.png'),\n",
                "    ('Equilibrium Optimizer Convergence Trajectories', '../output/eo_convergence.png'),\n",
                "    ('DDPG Continuous Action Output Distributions', '../output/ddpg_action_distributions.png'),\n",
                "    ('Comprehensive 7-Metric Grouped Bar Chart', '../output/final_comparison_barchart.png'),\n",
                "]\n",
                "\n",
                "for title, path in figures:\n",
                "    if os.path.exists(path):\n",
                "        print(f'=== {title} ===')\n",
                "        display(Image(filename=path))\n"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": ".venv",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.6"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

target_path = os.path.join("notebooks", "08_DDPG_GRU_AND_FINAL_COMPARISON.ipynb")
with open(target_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Created {target_path} successfully!")

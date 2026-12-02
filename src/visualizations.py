"""
visualizations.py - Generation of charts and evaluation plots for all 8 models:
- Confusion Matrices (2x4 grid)
- ROC Curves
- Training Curves
- EO Optimization Convergence Curves
- DDPG Action Distribution Histograms
- Final Model Comparison Grouped Bar Chart
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc

# Clean matplotlib styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({"font.size": 10, "figure.autolayout": True})


def plot_confusion_matrices(all_results, output_dir="output"):
    """Plot 2x4 grid of confusion matrices."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.ravel()

    for idx, (name, res) in enumerate(all_results.items()):
        ax = axes[idx]
        cm = res["Confusion Matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(f"{name}\nAcc: {res['Accuracy']:.4f} | F1: {res['F1 Score']:.4f}", fontsize=11, fontweight="bold")
        
        tick_marks = np.arange(2)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(["Normal (0)", "Attack (1)"])
        ax.set_yticklabels(["Normal (0)", "Attack (1)"])

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum() * 100:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight="bold"
                )
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")

    plt.suptitle("Confusion Matrices — All 8 Models on Untouched Test Set", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrices.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved: {save_path}")


def plot_roc_curves(all_results, y_test, output_dir="output"):
    """Plot ROC curves for all 8 models on one canvas."""
    plt.figure(figsize=(10, 8))

    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#17becf"
    ]

    for idx, (name, res) in enumerate(all_results.items()):
        if "y_prob" in res:
            y_prob = res["y_prob"]
        else:
            y_prob = res.get("predictions", None)
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = res["ROC-AUC"]
            plt.plot(fpr, tpr, color=colors[idx % len(colors)], lw=2, label=f"{name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Guess (AUC = 0.50)")
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.title("ROC Curves Comparison — Untouched Test Set", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(output_dir, "roc_curves.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved: {save_path}")


def plot_training_curves(histories, output_dir="output"):
    """Plot training and validation curves for recurrent models."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for name, hist in histories.items():
        if hist and "loss" in hist:
            epochs = range(1, len(hist["loss"]) + 1)
            axes[0].plot(epochs, hist["loss"], label=f"{name} Train")
            if "val_loss" in hist:
                axes[0].plot(epochs, hist["val_loss"], linestyle="--", label=f"{name} Val")

            if "accuracy" in hist:
                axes[1].plot(epochs, hist["accuracy"], label=f"{name} Train")
                if "val_accuracy" in hist:
                    axes[1].plot(epochs, hist["val_accuracy"], linestyle="--", label=f"{name} Val")

    axes[0].set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Binary Crossentropy Loss")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Recurrent Neural Network Training Trajectories", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved: {save_path}")


def plot_eo_convergence(eo_histories, output_dir="output"):
    """Plot Equilibrium Optimizer best fitness vs iteration."""
    plt.figure(figsize=(10, 6))

    for name, hist in eo_histories.items():
        if hist:
            iters = [h["iteration"] for h in hist]
            fitness = [h["best_fitness"] for h in hist]
            plt.plot(iters, fitness, marker="o", lw=2, label=f"{name} (Final: {fitness[-1]:.4f})")

    plt.title("Equilibrium Optimizer (EO) Convergence Trajectories", fontsize=13, fontweight="bold")
    plt.xlabel("EO Iteration", fontsize=11)
    plt.ylabel("Best Validation Fitness (Accuracy)", fontsize=11)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(output_dir, "eo_convergence.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved: {save_path}")


def plot_ddpg_action_distributions(ddpg_actions, output_dir="output"):
    """Plot histograms and distributions of continuous actions for all 4 DDPG models."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    for idx, (name, acts) in enumerate(ddpg_actions.items()):
        ax = axes[idx]
        acts = np.asarray(acts).ravel()
        ax.hist(acts, bins=50, color="#1f77b4", edgecolor="black", alpha=0.7, density=True)
        ax.axvline(0.5, color="red", linestyle="--", lw=2, label="Threshold (0.5)")
        ax.axvline(np.mean(acts), color="green", linestyle="-", lw=1.5, label=f"Mean: {np.mean(acts):.3f}")
        ax.axvline(np.median(acts), color="orange", linestyle=":", lw=1.5, label=f"Median: {np.median(acts):.3f}")

        ax.set_title(
            f"{name} Action Distribution\nMin: {np.min(acts):.3f}, Max: {np.max(acts):.3f}, Std: {np.std(acts):.3f}",
            fontsize=11, fontweight="bold"
        )
        ax.set_xlabel("Continuous Action [0.0 = Normal, 1.0 = Attack]")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("DDPG Continuous Action Output Distributions on Test Set", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(output_dir, "ddpg_action_distributions.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved: {save_path}")


def plot_final_comparison_barchart(df_comparison, output_dir="output"):
    """Plot grouped bar chart comparing the 7 metrics across all 8 models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "MCC", "ROC-AUC"]
    models = df_comparison["Model"].tolist()

    x = np.arange(len(models))
    width = 0.11

    plt.figure(figsize=(18, 8))

    colors = ["#2b5c8f", "#4682b4", "#5c9ebb", "#78b7c5", "#98d1d8", "#b8e3ea", "#d4eff2"]
    for i, metric in enumerate(metrics):
        values = df_comparison[metric].tolist()
        plt.bar(x + (i - 3) * width, values, width, label=metric, color=colors[i % len(colors)], edgecolor="black", linewidth=0.5)

    plt.xlabel("Models", fontsize=12, fontweight="bold")
    plt.ylabel("Score", fontsize=12, fontweight="bold")
    plt.title("Comprehensive 7-Metric Comparison Across All 8 Models (Untouched Test Set)", fontsize=14, fontweight="bold")
    plt.xticks(x, models, rotation=15, ha="right", fontsize=11, fontweight="bold")
    plt.ylim(0, 1.08)
    plt.legend(loc="upper right", ncol=4, frameon=True, fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    save_path = os.path.join(output_dir, "final_comparison_barchart.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved: {save_path}")

"""
metrics.py - Evaluation module for calculating the 7 required metrics and reporting confusion matrices.

Required 7 metrics:
1. Accuracy
2. Precision
3. Recall
4. F1 Score
5. Specificity
6. MCC (Matthews Correlation Coefficient)
7. ROC-AUC (using continuous prediction probabilities or scores)

Additional reporting:
- Confusion Matrix (TN, FP, FN, TP)
- Classification Report
- Actual vs Predicted Class Distribution
- Action Statistics (for DDPG models: min, max, mean, std, median)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    classification_report,
)


def evaluate_model_performance(y_true, y_pred, y_prob=None, model_name="Model", action_values=None):
    """
    Computes all 7 required metrics and detailed evaluation reports.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).
        y_prob: Continuous prediction scores or probabilities in [0, 1].
        model_name: Name of the model being evaluated.
        action_values: Optional raw continuous action values (for DDPG models).

    Returns:
        dict containing the 7 metrics, confusion matrix values, reports, and distributions.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # 2. 7 Required Metrics
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred))

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob).ravel()
        # Handle nan or inf if any
        y_prob_arr = np.nan_to_num(y_prob_arr, nan=0.5, posinf=1.0, neginf=0.0)
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob_arr))
        except Exception:
            roc_auc = float(roc_auc_score(y_true, y_pred))
    else:
        roc_auc = float(roc_auc_score(y_true, y_pred))

    actual_counts = {int(k): int(v) for k, v in zip(*np.unique(y_true, return_counts=True))}
    pred_counts = {int(k): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))}
    for c in [0, 1]:
        actual_counts.setdefault(c, 0)
        pred_counts.setdefault(c, 0)

    report_str = classification_report(y_true, y_pred, target_names=["Normal (0)", "Attack (1)"], digits=4)

    results = {
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "Specificity": spec,
        "MCC": mcc,
        "ROC-AUC": roc_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Confusion Matrix": cm,
        "Classification Report": report_str,
        "Actual Distribution": actual_counts,
        "Predicted Distribution": pred_counts,
    }

    # Continuous prediction statistics if probabilities provided
    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob).ravel()
        results["Continuous Prediction Stats"] = {
            "min": float(np.min(y_prob_arr)),
            "max": float(np.max(y_prob_arr)),
            "mean": float(np.mean(y_prob_arr)),
            "std": float(np.std(y_prob_arr)),
            "median": float(np.median(y_prob_arr)),
        }

    # Action statistics if provided
    if action_values is not None:
        act_arr = np.asarray(action_values).ravel()
        results["Action Stats"] = {
            "min": float(np.min(act_arr)),
            "max": float(np.max(act_arr)),
            "mean": float(np.mean(act_arr)),
            "std": float(np.std(act_arr)),
            "median": float(np.median(act_arr)),
        }

    return results


def print_evaluation_summary(res):
    """Print the complete formatted evaluation report."""
    print("=" * 75)
    print(f"EVALUATION REPORT: {res['Model']}")
    print("=" * 75)
    print(f"Accuracy    : {res['Accuracy']:.4f} ({res['Accuracy'] * 100:.2f}%)")
    print(f"Precision   : {res['Precision']:.4f}")
    print(f"Recall      : {res['Recall']:.4f}")
    print(f"F1 Score    : {res['F1 Score']:.4f}")
    print(f"Specificity : {res['Specificity']:.4f}")
    print(f"MCC         : {res['MCC']:.4f}")
    print(f"ROC-AUC     : {res['ROC-AUC']:.4f}")
    print("-" * 75)
    print(f"Confusion Matrix:\n{res['Confusion Matrix']}")
    print(f"TN: {res['TN']}, FP: {res['FP']}, FN: {res['FN']}, TP: {res['TP']}")
    print(f"Actual Distribution   : Class 0: {res['Actual Distribution'][0]}, Class 1: {res['Actual Distribution'][1]}")
    print(f"Predicted Distribution: Class 0: {res['Predicted Distribution'][0]}, Class 1: {res['Predicted Distribution'][1]}")
    if "Continuous Prediction Stats" in res:
        cps = res["Continuous Prediction Stats"]
        print("-" * 75)
        print(f"Continuous Prediction Statistics (Model Probabilities):")
        print(f"  Min   : {cps['min']:.6e}")
        print(f"  Max   : {cps['max']:.6f}")
        print(f"  Mean  : {cps['mean']:.6f}")
        print(f"  Std   : {cps['std']:.6f}")
        print(f"  Median: {cps['median']:.6f}")
    if "Action Stats" in res:
        ast = res["Action Stats"]
        print("-" * 75)
        print(f"Action Statistics (RL Continuous Policy Output):")
        print(f"  Min   : {ast['min']:.6f}")
        print(f"  Max   : {ast['max']:.6f}")
        print(f"  Mean  : {ast['mean']:.6f}")
        print(f"  Std   : {ast['std']:.6f}")
        print(f"  Median: {ast['median']:.6f}")
    print("=" * 75)

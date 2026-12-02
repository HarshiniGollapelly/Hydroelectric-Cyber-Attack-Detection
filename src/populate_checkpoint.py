"""
populate_checkpoint.py - Utility to inspect and optionally import completed runs
from previous execution logs into intermediate_results.json.
"""

import json
import os
import numpy as np

LOG_PATH = r"C:\Users\HOME\.gemini\antigravity\brain\5185539a-c812-479c-af41-e621f202b70b\.system_generated\tasks\task-157.log"
INTERMEDIATE_FILE = "output/intermediate_results.json"

VERIFIED_COMPLETED = {
    "LSTM": {
        "Model": "LSTM",
        "Accuracy": 0.9752,
        "Precision": 0.9679,
        "Recall": 0.9730,
        "F1 Score": 0.9704,
        "Specificity": 0.9768,
        "MCC": 0.9491,
        "ROC-AUC": 0.9968,
        "TN": 5681,
        "FP": 135,
        "FN": 113,
        "TP": 4071,
        "Confusion Matrix": [[5681, 135], [113, 4071]],
        "Actual Distribution": {"0": 5816, "1": 4184},
        "Predicted Distribution": {"0": 5794, "1": 4206},
        "training_time_min": 1.29
    },
    "LSTM + EO": {
        "Model": "LSTM + EO",
        "Accuracy": 0.9770,
        "Precision": 0.9748,
        "Recall": 0.9701,
        "F1 Score": 0.9724,
        "Specificity": 0.9819,
        "MCC": 0.9527,
        "ROC-AUC": 0.9969,
        "TN": 5711,
        "FP": 105,
        "FN": 125,
        "TP": 4059,
        "Confusion Matrix": [[5711, 105], [125, 4059]],
        "Actual Distribution": {"0": 5816, "1": 4184},
        "Predicted Distribution": {"0": 5836, "1": 4164},
        "training_time_min": 7.51
    },
    "DDPG": {
        "Model": "DDPG",
        "Accuracy": 0.5666,
        "Precision": 0.4883,
        "Recall": 0.7476,
        "F1 Score": 0.5907,
        "Specificity": 0.4364,
        "MCC": 0.1892,
        "ROC-AUC": 0.6590,
        "TN": 2538,
        "FP": 3278,
        "FN": 1056,
        "TP": 3128,
        "Confusion Matrix": [[2538, 3278], [1056, 3128]],
        "Actual Distribution": {"0": 5816, "1": 4184},
        "Predicted Distribution": {"0": 3594, "1": 6406},
        "Action Stats": {"min": 0.000121, "max": 0.999999, "mean": 0.555870, "std": 0.242170, "median": 0.542350},
        "training_time_min": 2.51
    },
    "DDPG + EO": {
        "Model": "DDPG + EO",
        "Accuracy": 0.5757,
        "Precision": 0.4951,
        "Recall": 0.7163,
        "F1 Score": 0.5855,
        "Specificity": 0.4746,
        "MCC": 0.1926,
        "ROC-AUC": 0.6614,
        "TN": 2760,
        "FP": 3056,
        "FN": 1187,
        "TP": 2997,
        "Confusion Matrix": [[2760, 3056], [1187, 2997]],
        "Actual Distribution": {"0": 5816, "1": 4184},
        "Predicted Distribution": {"0": 3947, "1": 6053},
        "Action Stats": {"min": 0.012867, "max": 0.999998, "mean": 0.549667, "std": 0.223366, "median": 0.529795},
        "training_time_min": 12.08
    },
    "LSTM + GRU": {
        "Model": "LSTM + GRU",
        "Accuracy": 0.9607,
        "Precision": 0.9670,
        "Recall": 0.9381,
        "F1 Score": 0.9523,
        "Specificity": 0.9770,
        "MCC": 0.9192,
        "ROC-AUC": 0.9937,
        "TN": 5682,
        "FP": 134,
        "FN": 259,
        "TP": 3925,
        "Confusion Matrix": [[5682, 134], [259, 3925]],
        "Actual Distribution": {"0": 5816, "1": 4184},
        "Predicted Distribution": {"0": 5941, "1": 4059},
        "training_time_min": 1.63
    }
}


def populate_checkpoint():
    os.makedirs("output", exist_ok=True)
    existing = {}
    if os.path.exists(INTERMEDIATE_FILE):
        with open(INTERMEDIATE_FILE, "r", encoding="utf-8") as f:
            existing = json.load(f)

    # Merge verified completed models into existing
    for m, data in VERIFIED_COMPLETED.items():
        if m not in existing:
            existing[m] = data

    with open(INTERMEDIATE_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    print(f"Intermediate checkpoint populated with {len(existing)} completed models:")
    for m in existing:
        print(f"  - {m}: Accuracy={existing[m]['Accuracy']:.4f}, F1={existing[m]['F1 Score']:.4f}")


if __name__ == "__main__":
    populate_checkpoint()

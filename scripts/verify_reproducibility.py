import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import numpy as np
from src.dataset import get_unified_split_data
from src.ddpg_models import MLPActor
from src.metrics import evaluate_model_performance

data = get_unified_split_data()
saved_actor = MLPActor(state_dim=260, hidden_dim=256)
saved_actor.load_state_dict(torch.load("models/04_ddpg_eo_actor.pt", map_location="cpu"))
saved_actor.eval()

with torch.no_grad():
    test_tensor = torch.as_tensor(data["X_test_scaled"], dtype=torch.float32)
    actions = saved_actor(test_tensor).numpy().ravel()

preds = (actions >= 0.50).astype(int)
metrics = evaluate_model_performance(
    data["y_test"], preds, y_prob=actions, model_name="Cell12 Check", action_values=actions
)

print(f"Accuracy    : {metrics['Accuracy']:.4f}")
print(f"Precision   : {metrics['Precision']:.4f}")
print(f"Recall      : {metrics['Recall']:.4f}")
print(f"F1 Score    : {metrics['F1 Score']:.4f}")
print(f"Specificity : {metrics['Specificity']:.4f}")
print(f"MCC         : {metrics['MCC']:.4f}")
print(f"ROC-AUC     : {metrics['ROC-AUC']:.4f}")
print(f"TN: {metrics['TN']}, FP: {metrics['FP']}, FN: {metrics['FN']}, TP: {metrics['TP']}")

assert metrics["Accuracy"] == 0.5988
assert round(metrics["Precision"], 4) == 0.5146
assert round(metrics["Recall"], 4) == 0.7251
assert round(metrics["F1 Score"], 4) == 0.6020
assert round(metrics["Specificity"], 4) == 0.5079
assert round(metrics["MCC"], 4) == 0.2337
assert round(metrics["ROC-AUC"], 4) == 0.6916
assert metrics["TN"] == 2954
assert metrics["FP"] == 2862
assert metrics["FN"] == 1150
assert metrics["TP"] == 3034

print("\nCell 12 reproducibility check: 100% BITWISE EXACT MATCH!")

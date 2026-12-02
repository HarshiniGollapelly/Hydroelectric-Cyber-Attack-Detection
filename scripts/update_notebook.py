"""
update_notebook.py - Updates notebooks/05_DDPG_EO.ipynb with the verified official metrics.
"""

import json

nb_path = "notebooks/05_DDPG_EO.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Update top markdown cell
md_src = "".join(nb["cells"][0]["source"])

old_str = """- **Locked Best Hyperparameters**:
  - `learning_rate`: `0.0003585789`
  - `gamma`: `0.9063179`
  - `tau`: `0.0084487`
  - `batch_size`: `185`
  - `validation_fitness`: `0.55620` (Validation Accuracy)
- **Official Verified Test Metrics**:
  - Accuracy: `0.5926` (59.26%)
  - Precision: `0.5105`
  - Recall: `0.6381`
  - F1 Score: `0.5672`
  - Specificity: `0.5598`
  - MCC: `0.1955`
  - ROC-AUC: `0.6651` (continuous actions)
  - Confusion Matrix: TN=3,256, FP=2,560, FN=1,514, TP=2,670"""

new_str = """- **Locked Best Hyperparameters**:
  - `learning_rate`: `0.0001360331`
  - `gamma`: `0.9445882`
  - `tau`: `0.0043372`
  - `batch_size`: `242`
  - `validation_fitness`: `0.55150` (Validation Accuracy)
- **Official Verified Test Metrics**:
  - Accuracy: `0.5988` (59.88%)
  - Precision: `0.5146`
  - Recall: `0.7251`
  - F1 Score: `0.6020`
  - Specificity: `0.5079`
  - MCC: `0.2337`
  - ROC-AUC: `0.6916` (continuous actions)
  - Confusion Matrix: TN=2,954, FP=2,862, FN=1,150, TP=3,034"""

if old_str in md_src:
    updated_md = md_src.replace(old_str, new_str)
    # Reconstruct list of lines
    lines = updated_md.splitlines(keepends=True)
    nb["cells"][0]["source"] = lines
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Notebook markdown successfully updated.")
else:
    print("WARNING: Target string not found in notebook.")

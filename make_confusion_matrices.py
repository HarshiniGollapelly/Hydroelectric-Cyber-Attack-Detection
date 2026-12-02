import matplotlib.pyplot as plt
import seaborn as sns
import os

# Output folder
output_folder = "confusion_matrices"
os.makedirs(output_folder, exist_ok=True)


# ============================================================
# 1. LSTM BASELINE
# ============================================================

cm_baseline = [
    [5652, 155],
    [173, 4011]
]

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_baseline,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Normal", "Cyberattack"],
    yticklabels=["Normal", "Cyberattack"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("LSTM Baseline - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(output_folder, "01_lstm_baseline_confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 2. LSTM + EO
# ============================================================

cm_lstm_eo = [
    [5692, 115],
    [68, 4116]
]

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_lstm_eo,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Normal", "Cyberattack"],
    yticklabels=["Normal", "Cyberattack"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("LSTM + EO - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(output_folder, "02_lstm_eo_confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("========================================")
print("Confusion matrices generated successfully!")
print("========================================")
print()
print("Files saved in:")
print(os.path.abspath(output_folder))
print()
print("1. 01_lstm_baseline_confusion_matrix.png")
print("2. 02_lstm_eo_confusion_matrix.png")
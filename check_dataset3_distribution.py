from pathlib import Path
import numpy as np
import pandas as pd
from backend.preprocessing import PreprocessingService

PROJECT_ROOT = Path(r"C:\Projects\HYDRO_CYBERSECURITY_PROJECT")

# IMPORTANT:
# This is the actual Dataset 1 training data used to train the models.
DATASET1 = PROJECT_ROOT / "data" / "processed" / "cleaned_dataset.csv"

# Dataset 3 being tested
DATASET3 = PROJECT_ROOT / "data" / "dataset3_100k.csv"


def inspect_dataset(service, path, name):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND:")
        print(path)
        return None

    print("Loading:", path)

    df = pd.read_csv(
        path,
        usecols=service.feature_names + ["Label"]
    )

    result = service.preprocess(df)

    X = result["scaled_data"]
    sequences = result["sequences"]

    print("\nRaw shape       :", df.shape)
    print("Scaled shape    :", X.shape)
    print("Sequence shape  :", sequences.shape)
    print("Missing values  :", result["missing_before_imputation"])

    print("\nScaled statistics:")
    print("Mean            :", float(np.mean(X)))
    print("Std             :", float(np.std(X)))
    print("Min             :", float(np.min(X)))
    print("Max             :", float(np.max(X)))
    print("Median          :", float(np.median(X)))

    return X


print("\nInitializing preprocessing service...")
service = PreprocessingService()

X1 = inspect_dataset(
    service,
    DATASET1,
    "DATASET 1 / ACTUAL TRAINING DATA"
)

X3 = inspect_dataset(
    service,
    DATASET3,
    "DATASET 3 / UNSEEN TEST DATA"
)


if X1 is not None and X3 is not None:

    print("\n" + "=" * 70)
    print("DATASET 1 vs DATASET 3 DISTRIBUTION DIFFERENCE")
    print("=" * 70)

    mean1 = np.mean(X1, axis=0)
    mean3 = np.mean(X3, axis=0)

    std1 = np.std(X1, axis=0)
    std3 = np.std(X3, axis=0)

    mean_diff = np.mean(np.abs(mean1 - mean3))
    std_diff = np.mean(np.abs(std1 - std3))

    print(
        "\nMean absolute feature-mean difference :",
        mean_diff
    )

    print(
        "Mean absolute feature-std difference  :",
        std_diff
    )

    print("\nInterpretation:")
    print("- Smaller values  -> distributions are more similar.")
    print("- Larger values   -> stronger distribution shift.")
    print("- These values alone do NOT prove the exact cause of low accuracy.")

    print("\nCompleted.")
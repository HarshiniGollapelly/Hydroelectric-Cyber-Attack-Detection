import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT EXISTING CSV TOPSIS SERVICE
# ============================================================

from backend.csv_topsis_service import CSVTopsisService


# ============================================================
# DATASETS
# ============================================================

DATASETS = [
    PROJECT_ROOT / "data" / "dataset3_100k.csv",
    PROJECT_ROOT / "data" / "dataset4_100k.csv",
    PROJECT_ROOT / "data" / "dataset5_100k.csv",
]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("HYDRO CYBERSECURITY - DATASET 3 / 4 / 5 TEST")
    print("=" * 80)
    print("Using existing four-model CSV TOPSIS pipeline")
    print("=" * 80)

    # Create the existing service
    service = CSVTopsisService()

    for dataset_path in DATASETS:

        print("\n")
        print("=" * 80)
        print(f"TESTING: {dataset_path.name}")
        print("=" * 80)

        if not dataset_path.exists():
            print(f"[SKIPPED] Dataset not found:")
            print(dataset_path)
            continue

        try:

            print(f"File: {dataset_path}")
            print("Starting analysis...")

            # ====================================================
            # USE EXISTING SERVICE
            # ====================================================

            result = service.run(str(dataset_path))

            print("\n")
            print("-" * 80)
            print(f"COMPLETED: {dataset_path.name}")
            print("-" * 80)

            print(result)

        except Exception as e:

            print("\n")
            print("-" * 80)
            print(f"ERROR: {dataset_path.name}")
            print("-" * 80)

            print(f"Error type : {type(e).__name__}")
            print(f"Error      : {e}")

            import traceback
            traceback.print_exc()

    print("\n")
    print("=" * 80)
    print("ALL DATASET TESTS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
from pathlib import Path

import pandas as pd


DATASET_DIR = Path("data/datasets/MachineLearningCVE")

print("Inspecting CIC-IDS2017 datasets...")

csv_files = sorted(DATASET_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {DATASET_DIR}"
    )

results = []

for file_path in csv_files:

    print(f"\nReading: {file_path.name}")

    df = pd.read_csv(
        file_path,
        low_memory=False,
        usecols=[" Label"]
    )

    labels = df[" Label"].astype(str).str.strip()

    label_counts = labels.value_counts()

    results.append({
        "Dataset": file_path.name,
        "Total Records": len(df),
        "BENIGN": label_counts.get("BENIGN", 0),
        "PortScan": label_counts.get("PortScan", 0),
        "Other Labels": sum(
            count
            for label, count in label_counts.items()
            if label not in ["BENIGN", "PortScan"]
        ),
    })

summary = pd.DataFrame(results)

print("\n========== DATASET COMPARISON ==========")

print(summary.to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========")

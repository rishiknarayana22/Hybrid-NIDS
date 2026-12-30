
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/random_forest_multiclass.joblib")

DATASET_PATH = Path(
    "data/datasets/MachineLearningCVE/"
    "Wednesday-workingHours.pcap_ISCX.csv"
)

CHUNK_SIZE = 20000


def main():

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)
    feature_columns = list(model.feature_names_in_)

    # Store prediction counts for each original attack category
    results = defaultdict(lambda: {
        "total": 0,
        "BENIGN": 0,
        "PORTSCAN": 0,
        "OTHER_ATTACK": 0
    })

    invalid_records = 0

    print("\nAnalyzing individual Wednesday attack categories...")

    for chunk in pd.read_csv(
        DATASET_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        original_labels = chunk["Label"].astype(str).str.strip()

        X = chunk[feature_columns].copy()

        for column in feature_columns:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        valid_mask = X.notna().all(axis=1)

        invalid_records += int((~valid_mask).sum())

        X = X.loc[valid_mask].astype("float32")
        original_labels = original_labels.loc[valid_mask]

        if X.empty:
            continue

        predictions = model.predict(X)

        for actual, predicted in zip(
            original_labels,
            predictions
        ):

            results[actual]["total"] += 1
            results[actual][predicted] += 1

    print("\n========== ATTACK CATEGORY ANALYSIS ==========")

    print("Invalid records skipped:", invalid_records)

    for attack, counts in sorted(results.items()):

        total = counts["total"]

        if total == 0:
            continue

        correct = counts.get(
            "BENIGN" if attack == "BENIGN" else "OTHER_ATTACK",
            0
        )

        recall = correct / total

        print(f"\nActual category: {attack}")
        print("Total records:", total)
        print("Predicted BENIGN:", counts["BENIGN"])
        print("Predicted PORTSCAN:", counts["PORTSCAN"])
        print("Predicted OTHER_ATTACK:", counts["OTHER_ATTACK"])
        print(f"Correct broad-class recall: {recall:.4f}")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()

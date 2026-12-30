from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DATASET_PATH = Path(
    "data/datasets/MachineLearningCVE/"
    "Wednesday-workingHours.pcap_ISCX.csv"
)

MODEL_PATH = Path(
    "models/random_forest_portscan.joblib"
)

OUTPUT_PATH = Path(
    "reports/wednesday_unseen_evaluation.csv"
)

CHUNK_SIZE = 50000
THRESHOLD = 0.50


def main():

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    class_names = list(model.classes_)
    portscan_index = class_names.index("PortScan")

    total_records = 0
    benign_records = 0
    other_attack_records = 0

    benign_flagged = 0
    other_attacks_flagged = 0

    results = []

    print("\nReading Wednesday dataset in chunks...")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            DATASET_PATH,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ),
        start=1
    ):

        chunk.columns = chunk.columns.str.strip()

        actual_labels = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        X = chunk.drop(columns=["Label"])

        # Replace infinite values with NaN
        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # The trained Random Forest cannot accept NaN.
        # Skip invalid records and report their count.
        valid_mask = X.notna().all(axis=1)

        X_valid = X.loc[valid_mask].copy()

        labels_valid = actual_labels.loc[
            valid_mask
        ]

        # Use exactly the same feature columns as training.
        X_valid = X_valid[
            model.feature_names_in_
        ]

        probabilities = model.predict_proba(
            X_valid
        )

        portscan_probabilities = probabilities[
            :, portscan_index
        ]

        predictions = (
            portscan_probabilities >= THRESHOLD
        )

        benign_mask = labels_valid.eq("BENIGN")
        other_attack_mask = ~benign_mask

        benign_count = int(benign_mask.sum())
        other_attack_count = int(other_attack_mask.sum())

        benign_false_alarms = int(
            (predictions & benign_mask.to_numpy()).sum()
        )

        other_attack_flags = int(
            (predictions & other_attack_mask.to_numpy()).sum()
        )

        total_records += len(chunk)
        benign_records += benign_count
        other_attack_records += other_attack_count

        benign_flagged += benign_false_alarms
        other_attacks_flagged += other_attack_flags

        results.append({
            "Chunk": chunk_number,
            "Records": len(chunk),
            "Valid records": len(X_valid),
            "Invalid records": int((~valid_mask).sum()),
            "BENIGN": benign_count,
            "Other attacks": other_attack_count,
            "BENIGN flagged as PortScan": benign_false_alarms,
            "Other attacks flagged as PortScan": other_attack_flags,
        })

        print(
            f"Processed chunk {chunk_number}: "
            f"{len(chunk)} records"
        )

    report = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== UNSEEN TRAFFIC EVALUATION ==========")

    print("Total records:", total_records)
    print("BENIGN records:", benign_records)
    print("Other attack records:", other_attack_records)

    print("\nBENIGN traffic flagged as PortScan:")
    print(benign_flagged)

    print("\nOther attacks flagged as PortScan:")
    print(other_attacks_flagged)

    if benign_records:
        print(
            "\nBENIGN false-positive rate:",
            round(
                benign_flagged / benign_records * 100,
                4
            ),
            "%"
        )

    if other_attack_records:
        print(
            "Other-attack PortScan flag rate:",
            round(
                other_attacks_flagged
                / other_attack_records * 100,
                4
            ),
            "%"
        )

    print("\nSaved chunk report to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

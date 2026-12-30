
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_DIR = Path("data/datasets/MachineLearningCVE")

CHUNK_SIZE = 20000

DATASET_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]


def normalize_label(label):

    label = str(label).strip()

    if label == "BENIGN":
        return "BENIGN"

    if label == "PortScan":
        return "PORTSCAN"

    return "OTHER_ATTACK"


def main():

    counts = {
        "BENIGN": 0,
        "PORTSCAN": 0,
        "OTHER_ATTACK": 0,
    }

    invalid_rows = 0

    print("Analysing training datasets...")

    for filename in DATASET_FILES:

        file_path = DATASET_DIR / filename

        print(f"\nProcessing: {filename}")

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk.columns = chunk.columns.str.strip()

            chunk["Label"] = (
                chunk["Label"].apply(normalize_label)
            )

            feature_columns = [
                column for column in chunk.columns
                if column != "Label"
            ]

            for column in feature_columns:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce"
                )

            chunk = chunk.replace(
                [np.inf, -np.inf],
                np.nan
            )

            invalid_mask = chunk.isna().any(axis=1)

            invalid_rows += int(invalid_mask.sum())

            valid_chunk = chunk.loc[~invalid_mask]

            chunk_counts = valid_chunk["Label"].value_counts()

            for label, count in chunk_counts.items():
                counts[label] += int(count)

    print("\n========== MULTICLASS DATA SUMMARY ==========")

    for label, count in counts.items():
        print(f"{label}: {count:,}")

    print(f"\nInvalid rows: {invalid_rows:,}")

    print("\n========== SAMPLING PLAN ==========")

    # Proposed maximum number of records per class
    sample_limit = 100000

    for label, count in counts.items():

        selected = min(count, sample_limit)

        print(
            f"{label}: {selected:,} "
            f"of {count:,} available records"
        )


if __name__ == "__main__":
    main()

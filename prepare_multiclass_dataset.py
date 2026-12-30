
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_DIR = Path("data/datasets/MachineLearningCVE")

OUTPUT_PATH = Path(
    "data/processed/multiclass_dataset.csv"
)

CHUNK_SIZE = 20000
SAMPLE_LIMIT = 100000
RANDOM_STATE = 42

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

    rng = np.random.default_rng(RANDOM_STATE)

    reservoirs = {
        "BENIGN": pd.DataFrame(),
        "PORTSCAN": pd.DataFrame(),
        "OTHER_ATTACK": pd.DataFrame(),
    }

    expected_features = None

    invalid_rows = 0
    processed_rows = 0

    print("Preparing balanced multiclass dataset...")

    for filename in DATASET_FILES:

        file_path = DATASET_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(file_path)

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
                column
                for column in chunk.columns
                if column != "Label"
            ]

            if expected_features is None:
                expected_features = feature_columns

            elif feature_columns != expected_features:
                raise ValueError(
                    f"Feature columns differ in {filename}"
                )

            # Convert features to numeric
            for column in feature_columns:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce"
                )

            # Replace infinite values
            chunk = chunk.replace(
                [np.inf, -np.inf],
                np.nan
            )

            # Remove invalid records
            valid_mask = (
                chunk[feature_columns]
                .notna()
                .all(axis=1)
            )

            invalid_rows += int((~valid_mask).sum())

            chunk = chunk.loc[valid_mask].copy()

            processed_rows += len(chunk)

            # Keep a uniform random sample per class
            for label in reservoirs:

                class_chunk = chunk[
                    chunk["Label"] == label
                ].copy()

                if class_chunk.empty:
                    continue

                class_chunk["_priority"] = rng.random(
                    len(class_chunk)
                )

                candidates = pd.concat(
                    [
                        reservoirs[label],
                        class_chunk
                    ],
                    ignore_index=True
                )

                # Keep the records with the smallest
                # random priorities.
                reservoirs[label] = (
                    candidates.nsmallest(
                        SAMPLE_LIMIT,
                        "_priority"
                    )
                    .reset_index(drop=True)
                )

        print("Completed:", filename)

    # Check that every class has enough records
    for label, sample in reservoirs.items():

        if sample.empty:
            raise ValueError(
                f"No valid records found for {label}"
            )

    # Combine the three sampled classes
    combined = pd.concat(
        reservoirs.values(),
        ignore_index=True
    )

    # Remove temporary sampling column
    combined = combined.drop(
        columns=["_priority"]
    )

    # Shuffle records reproducibly
    combined = combined.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== SAMPLING SUMMARY ==========")

    print("Valid records processed:", processed_rows)
    print("Invalid records removed:", invalid_rows)
    print("Total sampled records:", len(combined))
    print("Feature count:", len(expected_features))

    print("\nClass distribution:")
    print(combined["Label"].value_counts())

    print("\nSaved dataset to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

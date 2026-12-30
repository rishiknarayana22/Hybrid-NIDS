
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_DIR = Path("data/datasets/MachineLearningCVE")

OUTPUT_PATH = Path(
    "data/processed/multiclass_dataset_v2.csv"
)

CHUNK_SIZE = 20000
BENIGN_LIMIT = 100000
PORTSCAN_LIMIT = 100000
ATTACK_CATEGORY_LIMIT = 10000
RANDOM_STATE = 42

# All eight CIC-IDS2017 CSV files
DATASET_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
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


def get_sample_limit(attack_type):

    broad_label = normalize_label(attack_type)

    if broad_label == "BENIGN":
        return BENIGN_LIMIT

    if broad_label == "PORTSCAN":
        return PORTSCAN_LIMIT

    return ATTACK_CATEGORY_LIMIT


def main():

    rng = np.random.default_rng(RANDOM_STATE)

    # Separate reservoir for each original label.
    reservoirs = {}

    expected_features = None

    invalid_rows = 0
    processed_rows = 0

    print("Preparing Model V2 multiclass dataset...")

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

            # Preserve original attack category
            chunk["AttackType"] = (
                chunk["Label"].astype(str).str.strip()
            )

            # Create the three broad classes
            chunk["Label"] = (
                chunk["AttackType"].apply(normalize_label)
            )

            feature_columns = [
                column
                for column in chunk.columns
                if column not in ["Label", "AttackType"]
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

            # Remove infinite and missing values
            chunk = chunk.replace(
                [np.inf, -np.inf],
                np.nan
            )

            valid_mask = (
                chunk[feature_columns]
                .notna()
                .all(axis=1)
            )

            invalid_rows += int((~valid_mask).sum())

            chunk = chunk.loc[valid_mask].copy()

            processed_rows += len(chunk)

            # Sample separately for each original category
            for attack_type in chunk["AttackType"].unique():

                category_chunk = chunk[
                    chunk["AttackType"] == attack_type
                ].copy()

                if attack_type not in reservoirs:
                    reservoirs[attack_type] = pd.DataFrame()

                limit = get_sample_limit(attack_type)

                category_chunk["_priority"] = rng.random(
                    len(category_chunk)
                )

                candidates = pd.concat(
                    [
                        reservoirs[attack_type],
                        category_chunk
                    ],
                    ignore_index=True
                )

                reservoirs[attack_type] = (
                    candidates.nsmallest(
                        limit,
                        "_priority"
                    )
                    .reset_index(drop=True)
                )

        print("Completed:", filename)

    # Combine all category samples
    if not reservoirs:
        raise ValueError("No valid records were collected.")

    combined = pd.concat(
        reservoirs.values(),
        ignore_index=True
    )

    combined = combined.drop(
        columns=["_priority"]
    )

    # Shuffle reproducibly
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

    print("\n========== V2 DATASET SUMMARY ==========")

    print("Valid records processed:", processed_rows)
    print("Invalid records removed:", invalid_rows)
    print("Total sampled records:", len(combined))
    print("Feature count:", len(expected_features))

    print("\nBroad class distribution:")
    print(combined["Label"].value_counts())

    print("\nOriginal attack-category distribution:")
    print(combined["AttackType"].value_counts())

    print("\nSaved V2 dataset to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

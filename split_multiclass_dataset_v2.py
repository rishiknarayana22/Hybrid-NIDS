
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


INPUT_PATH = Path(
    "data/processed/multiclass_dataset_v2_clean.csv"
)

TRAIN_PATH = Path(
    "data/processed/multiclass_train_v2.csv"
)

TEST_PATH = Path(
    "data/processed/multiclass_test_v2.csv"
)


def main():

    print("Loading cleaned V2 dataset...")

    df = pd.read_csv(INPUT_PATH)

    feature_columns = [
        column
        for column in df.columns
        if column not in ["Label", "AttackType"]
    ]

    X = df[feature_columns]

    # Preserve the three broad prediction classes
    y = df["Label"]

    # Stratify using the original attack categories
    stratification_labels = df["AttackType"]

    # Identical feature records must remain together
    groups = pd.util.hash_pandas_object(
        X,
        index=False
    ).to_numpy()

    print("Dataset shape:", df.shape)
    print("Feature count:", len(feature_columns))

    print("\nCreating stratified group split...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            stratification_labels,
            groups
        )
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\n========== V2 SPLIT SUMMARY ==========")

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    print(
        "Training percentage:",
        round(len(train_df) / len(df) * 100, 2),
        "%"
    )

    print(
        "Testing percentage:",
        round(len(test_df) / len(df) * 100, 2),
        "%"
    )

    print("\nTraining broad class distribution:")
    print(train_df["Label"].value_counts())

    print("\nTesting broad class distribution:")
    print(test_df["Label"].value_counts())

    print("\nTraining original attack categories:")
    print(train_df["AttackType"].value_counts())

    print("\nTesting original attack categories:")
    print(test_df["AttackType"].value_counts())

    print("\nUnique training groups:", len(train_groups))
    print("Unique testing groups:", len(test_groups))
    print("Overlapping groups:", len(overlap))

    if overlap:
        raise RuntimeError(
            "Data leakage detected: feature groups overlap!"
        )

    # Save both datasets
    TRAIN_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("\nSaved training data to:", TRAIN_PATH)
    print("Saved testing data to:", TEST_PATH)

    print("\nV2 group-aware split completed.")


if __name__ == "__main__":
    main()

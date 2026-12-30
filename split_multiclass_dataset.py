
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


INPUT_PATH = Path(
    "data/processed/multiclass_dataset_clean.csv"
)

TRAIN_PATH = Path(
    "data/processed/multiclass_train.csv"
)

TEST_PATH = Path(
    "data/processed/multiclass_test.csv"
)


def main():

    print("Loading cleaned multiclass dataset...")

    df = pd.read_csv(INPUT_PATH)

    print("Dataset shape:", df.shape)

    # Separate features and labels
    X = df.drop(columns=["Label"])
    y = df["Label"]

    # Create groups from identical feature records.
    # Identical records must remain in the same split.
    groups = pd.util.hash_pandas_object(
        X,
        index=False
    ).to_numpy()

    print("\nCreating stratified group split...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    # Verify that no feature groups overlap
    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\n========== SPLIT SUMMARY ==========")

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

    print("\nTraining class distribution:")
    print(train_df["Label"].value_counts())

    print("\nTesting class distribution:")
    print(test_df["Label"].value_counts())

    print("\nUnique training groups:", len(train_groups))
    print("Unique testing groups:", len(test_groups))
    print("Overlapping groups:", len(overlap))

    if overlap:
        raise RuntimeError(
            "Data leakage detected: feature groups overlap!"
        )

    # Save the datasets
    TRAIN_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("\nSaved training data to:", TRAIN_PATH)
    print("Saved testing data to:", TEST_PATH)

    print("\nGroup-aware split completed successfully.")


if __name__ == "__main__":
    main()

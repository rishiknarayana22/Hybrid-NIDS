
from pathlib import Path

import pandas as pd


INPUT_PATH = Path(
    "data/processed/multiclass_dataset_v2.csv"
)

OUTPUT_PATH = Path(
    "data/processed/multiclass_dataset_v2_clean.csv"
)


def main():

    print("Loading V2 dataset...")

    df = pd.read_csv(INPUT_PATH)

    print("Original shape:", df.shape)

    feature_columns = [
        column
        for column in df.columns
        if column not in ["Label", "AttackType"]
    ]

    X = df[feature_columns]

    print("\nCreating feature groups...")

    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    analysis = pd.DataFrame({
        "group": groups.to_numpy(),
        "Label": df["Label"].to_numpy(),
        "AttackType": df["AttackType"].to_numpy()
    })

    group_summary = analysis.groupby("group").agg(
        broad_label_count=("Label", "nunique"),
        attack_type_count=("AttackType", "nunique")
    )

    # Remove groups where identical features have
    # conflicting broad labels OR original attack types.
    conflicting_groups = group_summary[
        (group_summary["broad_label_count"] > 1)
        | (group_summary["attack_type_count"] > 1)
    ].index

    conflict_mask = groups.isin(conflicting_groups)

    removed_records = int(conflict_mask.sum())

    cleaned = df.loc[~conflict_mask].copy()

    print("\n========== V2 CLEANING SUMMARY ==========")

    print("Original records:", len(df))
    print("Conflicting feature groups:", len(conflicting_groups))
    print("Removed ambiguous records:", removed_records)
    print("Remaining records:", len(cleaned))

    print("\nBroad class distribution:")
    print(cleaned["Label"].value_counts())

    print("\nOriginal attack-category distribution:")
    print(cleaned["AttackType"].value_counts())

    cleaned.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved cleaned dataset to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()

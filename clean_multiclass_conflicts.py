import pandas as pd

INPUT_PATH = "data/processed/multiclass_dataset.csv"

OUTPUT_PATH = "data/processed/multiclass_dataset_clean.csv"


def main():

    print("Loading multiclass dataset...")

    df = pd.read_csv(INPUT_PATH)

    print("Original shape:", df.shape)

    X = df.drop(columns=["Label"])

    print("\nCreating feature groups...")

    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    analysis = pd.DataFrame({
        "group": groups,
        "label": df["Label"]
    })

    label_counts = analysis.groupby(
        "group"
    )["label"].nunique()

    conflicting_groups = label_counts[
        label_counts > 1
    ].index

    print(
        "Conflicting feature groups:",
        len(conflicting_groups)
    )

    conflict_mask = groups.isin(conflicting_groups)

    removed_records = int(conflict_mask.sum())

    cleaned = df.loc[~conflict_mask].copy()

    print("\n========== CLEANING SUMMARY ==========")

    print("Original records:", len(df))
    print("Removed ambiguous records:", removed_records)
    print("Remaining records:", len(cleaned))

    print("\nFinal class distribution:")
    print(cleaned["Label"].value_counts())

    cleaned.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved cleaned dataset to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()

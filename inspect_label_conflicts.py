import pandas as pd

DATASET_PATH = "data/processed/multiclass_dataset.csv"


def main():

    print("Loading multiclass dataset...")

    df = pd.read_csv(DATASET_PATH)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    print("Creating feature groups...")

    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    analysis = pd.DataFrame({
        "group": groups,
        "label": y
    })

    label_counts = analysis.groupby(
        "group"
    )["label"].nunique()

    conflicting_groups = label_counts[
        label_counts > 1
    ].index

    print("\nConflicting groups:", len(conflicting_groups))

    for number, group_id in enumerate(
        conflicting_groups,
        start=1
    ):

        indices = analysis.index[
            analysis["group"] == group_id
        ]

        print(f"\n========== CONFLICT {number} ==========")

        print("Number of records:", len(indices))

        print("\nLabels:")
        print(y.iloc[indices].value_counts())

        print("\nFeature values:")

        print(X.iloc[indices].head(3).to_string())

    print("\n========== INSPECTION COMPLETE ==========")


if __name__ == "__main__":
    main()

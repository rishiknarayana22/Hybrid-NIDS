
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(
    "models/random_forest_multiclass_v2.joblib"
)

TEST_PATH = Path(
    "data/processed/multiclass_test_v2.csv"
)


def main():

    print("Loading V2 model and test dataset...")

    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_columns = list(model.feature_names_in_)

    X_test = test_df[feature_columns].astype("float32")

    actual_broad_labels = test_df["Label"]
    original_attack_types = test_df["AttackType"]

    print("Test records:", len(test_df))

    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    results = pd.DataFrame({
        "AttackType": original_attack_types,
        "ActualLabel": actual_broad_labels,
        "PredictedLabel": predictions
    })

    print("\n========== ATTACK CATEGORY RESULTS ==========")

    for attack_type, group in results.groupby(
        "AttackType",
        sort=True
    ):

        total = len(group)

        # For each original category, check whether
        # the broad class was predicted correctly.
        correct = (
            group["ActualLabel"] == group["PredictedLabel"]
        ).sum()

        recall = correct / total

        predicted_benign = (
            group["PredictedLabel"] == "BENIGN"
        ).sum()

        predicted_portscan = (
            group["PredictedLabel"] == "PORTSCAN"
        ).sum()

        predicted_other = (
            group["PredictedLabel"] == "OTHER_ATTACK"
        ).sum()

        print(f"\nAttack category: {attack_type}")
        print("Total records:", total)
        print("Correct broad-class predictions:", correct)
        print(f"Broad-class recall: {recall:.4f}")
        print("Predicted BENIGN:", predicted_benign)
        print("Predicted PORTSCAN:", predicted_portscan)
        print("Predicted OTHER_ATTACK:", predicted_other)

    print("\nCategory evaluation completed.")


if __name__ == "__main__":
    main()

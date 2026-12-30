from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


DATASET_PATH = Path(
    "data/processed/portscan_cleaned.csv"
)

MODEL_PATH = Path(
    "models/random_forest_portscan.joblib"
)

OUTPUT_PATH = Path(
    "reports/missed_detections.csv"
)


def main():
    print("Loading dataset and trained model...")

    df = pd.read_csv(DATASET_PATH)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    model = joblib.load(MODEL_PATH)

    # Recreate the original training/testing split
    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_test = X.iloc[test_indices]
    y_test = y.iloc[test_indices]

    print("Predicting test records...")

    predictions = model.predict(X_test)

    # Identify incorrectly classified records
    results = X_test.copy()

    results["Actual_Label"] = y_test
    results["Predicted_Label"] = predictions

    missed = results[
        (results["Actual_Label"] == "PortScan")
        & (results["Predicted_Label"] == "BENIGN")
    ].copy()

    print("\n========== MISSED PORTSCAN RECORDS ==========")

    print("Total missed detections:", len(missed))

    if missed.empty:
        print("No missed PortScan records found.")
        return

    # Display selected feature values
    important_features = [
        "Total Length of Fwd Packets",
        "Fwd Packet Length Mean",
        "Flow Duration",
        "Average Packet Size",
        "Fwd Packet Length Max",
        "PSH Flag Count",
        "Flow IAT Max",
    ]

    print("\nMissed record feature values:")

    print(
        missed[
            important_features
            + ["Actual_Label", "Predicted_Label"]
        ].to_string()
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    missed.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved missed detections to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

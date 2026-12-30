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
    "reports/missed_detection_confidence.csv"
)


def main():
    print("Loading dataset and model...")

    df = pd.read_csv(DATASET_PATH)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    model = joblib.load(MODEL_PATH)

    # Recreate the original test split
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

    print("Calculating prediction probabilities...")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    # Find the probability column for each class
    class_names = list(model.classes_)

    benign_index = class_names.index("BENIGN")
    portscan_index = class_names.index("PortScan")

    results = X_test.copy()

    results["Actual_Label"] = y_test
    results["Predicted_Label"] = predictions

    results["BENIGN_Probability"] = (
        probabilities[:, benign_index]
    )

    results["PortScan_Probability"] = (
        probabilities[:, portscan_index]
    )

    # Select missed PortScan detections
    missed = results[
        (results["Actual_Label"] == "PortScan")
        & (results["Predicted_Label"] == "BENIGN")
    ].copy()

    print("\n========== MISSED DETECTION CONFIDENCE ==========")

    if missed.empty:
        print("No missed detections found.")
        return

    display_columns = [
        "Actual_Label",
        "Predicted_Label",
        "BENIGN_Probability",
        "PortScan_Probability",
    ]

    print(
        missed[display_columns].to_string()
    )

    # Save results
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    missed.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved confidence analysis to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

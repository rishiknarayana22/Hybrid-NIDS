
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


MODEL_PATH = Path("models/random_forest_multiclass.joblib")

DATASET_PATH = Path(
    "data/datasets/MachineLearningCVE/"
    "Wednesday-workingHours.pcap_ISCX.csv"
)

REPORT_PATH = Path(
    "reports/unseen_day_evaluation.txt"
)

CHUNK_SIZE = 20000

LABELS = [
    "BENIGN",
    "PORTSCAN",
    "OTHER_ATTACK"
]


def normalize_label(label):

    label = str(label).strip()

    if label == "BENIGN":
        return "BENIGN"

    if label == "PortScan":
        return "PORTSCAN"

    return "OTHER_ATTACK"


def main():

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    feature_columns = list(model.feature_names_in_)

    print("Model loaded.")
    print("Expected features:", len(feature_columns))

    y_true_all = []
    y_pred_all = []

    valid_records = 0
    invalid_records = 0

    print("\nEvaluating Wednesday dataset...")

    for chunk in pd.read_csv(
        DATASET_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError("Dataset has no Label column.")

        missing_features = [
            column for column in feature_columns
            if column not in chunk.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        actual_labels = (
            chunk["Label"].apply(normalize_label)
        )

        X = chunk[feature_columns].copy()

        for column in feature_columns:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        valid_mask = X.notna().all(axis=1)

        invalid_records += int((~valid_mask).sum())

        X = X.loc[valid_mask].astype("float32")
        actual_labels = actual_labels.loc[valid_mask]

        if X.empty:
            continue

        predictions = model.predict(X)

        y_true_all.extend(actual_labels.tolist())
        y_pred_all.extend(predictions.tolist())

        valid_records += len(X)

        print(
            f"Processed {valid_records:,} valid records..."
        )

    if not y_true_all:
        raise ValueError("No valid records were evaluated.")

    accuracy = accuracy_score(
        y_true_all,
        y_pred_all
    )

    report = classification_report(
        y_true_all,
        y_pred_all,
        labels=LABELS,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true_all,
        y_pred_all,
        labels=LABELS
    )

    print("\n========== UNSEEN-DAY RESULTS ==========")

    print("Valid records:", valid_records)
    print("Invalid records:", invalid_records)

    print(f"\nAccuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w") as file:

        file.write("UNSEEN-DAY EVALUATION: WEDNESDAY\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Valid records: {valid_records}\n")
        file.write(f"Invalid records: {invalid_records}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)

        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    print("\nReport saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()

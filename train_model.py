from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit


DATASET_PATH = Path("data/processed/portscan_cleaned.csv")
MODEL_PATH = Path("models/random_forest_portscan.joblib")
REPORT_PATH = Path("reports/model_evaluation.txt")

RANDOM_STATE = 42
TEST_SIZE = 0.20


def main():
    print("Loading cleaned dataset...")

    df = pd.read_csv(DATASET_PATH)

    # Separate features and target
    X = df.drop(columns=["Label"])
    y = df["Label"]

    print("Dataset shape:", df.shape)

    # Create a group ID for each unique feature row.
    # Identical feature rows must stay in the same split.
    print("\nCreating duplicate groups...")

    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    print("Unique feature groups:", groups.nunique())

    # Split by group to prevent duplicate leakage
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\n========== DATA SPLIT ==========")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("Overlapping groups:", len(overlap))

    if overlap:
        raise RuntimeError(
            "Duplicate groups leaked across the data split."
        )

    print("\nTraining label distribution:")
    print(y_train.value_counts())

    print("\nTesting label distribution:")
    print(y_test.value_counts())

    # Train Random Forest
    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    print("Training completed.")

    # Evaluate model
    print("\n========== MODEL EVALUATION ==========")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["BENIGN", "PortScan"]
    )

    print("Accuracy:", round(accuracy, 4))

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(matrix)

    # Save model and report
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w") as report_file:
        report_file.write("Random Forest Evaluation\n\n")
        report_file.write(f"Accuracy: {accuracy:.4f}\n\n")
        report_file.write(report)
        report_file.write("\nConfusion Matrix:\n")
        report_file.write(str(matrix))
        report_file.write("\n\n")
        report_file.write(
            f"Training records: {len(X_train)}\n"
        )
        report_file.write(
            f"Testing records: {len(X_test)}\n"
        )
        report_file.write(
            f"Overlapping groups: {len(overlap)}\n"
        )

    print("\n========== SAVED FILES ==========")
    print("Model:", MODEL_PATH)
    print("Evaluation report:", REPORT_PATH)


if __name__ == "__main__":
    main()

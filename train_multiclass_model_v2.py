
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


TRAIN_PATH = Path("data/processed/multiclass_train_v2.csv")
TEST_PATH = Path("data/processed/multiclass_test_v2.csv")

MODEL_PATH = Path("models/random_forest_multiclass_v2.joblib")
REPORT_PATH = Path("reports/multiclass_model_evaluation_v2.txt")

LABELS = ["BENIGN", "PORTSCAN", "OTHER_ATTACK"]


def main():

    print("Loading V2 training and testing datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Exclude both target columns from model features
    feature_columns = [
        column for column in train_df.columns
        if column not in ["Label", "AttackType"]
    ]

    X_train = train_df[feature_columns].astype("float32")
    y_train = train_df["Label"]

    X_test = test_df[feature_columns].astype("float32")
    y_test = test_df["Label"]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", len(feature_columns))

    print("\nInitializing Random Forest V2...")

    model = RandomForestClassifier(
        n_estimators=80,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=2,
        random_state=42,
        class_weight="balanced"
    )

    print("\nTraining V2 model...")
    print("Please wait.")

    model.fit(X_train, y_train)

    print("\nTraining completed.")

    print("\nEvaluating V2 model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS
    )

    print("\n========== V2 MODEL RESULTS ==========")

    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    # Save the model separately from V1
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    # Save evaluation report
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w") as file:

        file.write("MULTICLASS RANDOM FOREST V2 EVALUATION\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Training records: {len(X_train)}\n")
        file.write(f"Testing records: {len(X_test)}\n")
        file.write(f"Features: {len(feature_columns)}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)

        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    print("\nV2 model saved to:", MODEL_PATH)
    print("V2 evaluation saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()

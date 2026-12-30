
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


TRAIN_PATH = Path("data/processed/multiclass_train.csv")
TEST_PATH = Path("data/processed/multiclass_test.csv")

MODEL_PATH = Path("models/random_forest_multiclass.joblib")
REPORT_PATH = Path("reports/multiclass_model_evaluation.txt")


def main():

    print("Loading training and testing datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["Label"]).astype("float32")
    y_train = train_df["Label"]

    X_test = test_df.drop(columns=["Label"]).astype("float32")
    y_test = test_df["Label"]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", X_train.shape[1])

    print("\nInitializing Random Forest...")

    model = RandomForestClassifier(
        n_estimators=80,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=2,
        random_state=42,
        class_weight="balanced"
    )

    print("\nTraining model...")
    print("This may take some time.")

    model.fit(X_train, y_train)

    print("\nTraining completed.")

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    labels = [
        "BENIGN",
        "PORTSCAN",
        "OTHER_ATTACK"
    ]

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("\n========== MODEL RESULTS ==========")

    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    # Save trained model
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

        file.write("MULTICLASS RANDOM FOREST EVALUATION\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Training records: {len(X_train)}\n")
        file.write(f"Testing records: {len(X_test)}\n")
        file.write(f"Features: {X_train.shape[1]}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)

        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    print("\nModel saved to:", MODEL_PATH)
    print("Evaluation saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()

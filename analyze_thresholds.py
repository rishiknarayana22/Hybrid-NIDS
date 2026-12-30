from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


DATASET_PATH = Path(
    "data/processed/portscan_cleaned.csv"
)

MODEL_PATH = Path(
    "models/random_forest_portscan.joblib"
)

THRESHOLDS = [0.50, 0.40, 0.30, 0.20, 0.10]


def main():
    print("Loading dataset and model...")

    df = pd.read_csv(DATASET_PATH)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    model = joblib.load(MODEL_PATH)

    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    _, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_test = X.iloc[test_indices]
    y_test = y.iloc[test_indices]

    probabilities = model.predict_proba(X_test)

    portscan_index = list(model.classes_).index(
        "PortScan"
    )

    portscan_probabilities = probabilities[
        :, portscan_index
    ]

    actual = (y_test == "PortScan").astype(int)

    print("\n========== THRESHOLD COMPARISON ==========")

    for threshold in THRESHOLDS:

        predicted = (
            portscan_probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            actual,
            predicted,
            zero_division=0
        )

        recall = recall_score(
            actual,
            predicted,
            zero_division=0
        )

        f1 = f1_score(
            actual,
            predicted,
            zero_division=0
        )

        print(f"\nThreshold: {threshold:.2f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(f"True positives:  {tp}")
        print(f"False positives: {fp}")
        print(f"False negatives: {fn}")
        print(f"True negatives:  {tn}")


if __name__ == "__main__":
    main()

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DATASET_PATH = Path(
    "data/datasets/MachineLearningCVE/"
    "Wednesday-workingHours.pcap_ISCX.csv"
)

MODEL_PATH = Path(
    "models/random_forest_portscan.joblib"
)

OUTPUT_PATH = Path(
    "reports/attack_prediction_breakdown.csv"
)

CHUNK_SIZE = 50000
THRESHOLD = 0.50


def main():

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    portscan_index = list(model.classes_).index(
        "PortScan"
    )

    summaries = []

    print("\nAnalyzing attack categories...")

    for chunk in pd.read_csv(
        DATASET_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        labels = chunk["Label"].astype(str).str.strip()

        X = chunk.drop(columns=["Label"])

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        valid_mask = X.notna().all(axis=1)

        X_valid = X.loc[valid_mask].copy()
        labels_valid = labels.loc[valid_mask]

        X_valid = X_valid[model.feature_names_in_]

        probabilities = model.predict_proba(X_valid)

        predictions = (
            probabilities[:, portscan_index]
            >= THRESHOLD
        )

        chunk_results = pd.DataFrame({
            "Actual_Label": labels_valid.to_numpy(),
            "Predicted_PortScan": predictions
        })

        summary = chunk_results.groupby(
            "Actual_Label"
        )["Predicted_PortScan"].agg(
            Total_Valid="count",
            Flagged_As_PortScan="sum"
        )

        summaries.append(summary)

    final_summary = pd.concat(summaries)

    final_summary = final_summary.groupby(
        level=0
    ).sum()

    final_summary["Flag_Rate_Percent"] = (
        final_summary["Flagged_As_PortScan"]
        / final_summary["Total_Valid"]
        * 100
    )

    final_summary = final_summary.sort_values(
        by="Flag_Rate_Percent",
        ascending=False
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_summary.to_csv(OUTPUT_PATH)

    print("\n========== ATTACK CATEGORY BREAKDOWN ==========")

    print(final_summary.to_string())

    print("\nSaved report to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

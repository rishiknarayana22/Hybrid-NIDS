
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/random_forest_multiclass_v2.joblib")
FLOW_CSV = Path(
    "~/CICFlowMeter/test-output-suspicious/"
    "suspicious_traffic.pcap_Flow.csv"
)
TRAINING_CSV = Path("data/processed/multiclass_dataset_v2.csv")

SPECIAL_MAPPINGS = {
    "Destination Port": "Dst Port",
    "Total Fwd Packets": "Total Fwd Packet",
    "Total Backward Packets": "Total Bwd packets",
    "Total Length of Fwd Packets": "Total Length of Fwd Packet",
    "Total Length of Bwd Packets": "Total Length of Bwd Packet",
    "Min Packet Length": "Packet Length Min",
    "Max Packet Length": "Packet Length Max",
    "Avg Fwd Segment Size": "Fwd Segment Size Avg",
    "Avg Bwd Segment Size": "Bwd Segment Size Avg",
    "Fwd Avg Bytes/Bulk": "Fwd Bytes/Bulk Avg",
    "Fwd Avg Packets/Bulk": "Fwd Packet/Bulk Avg",
    "Fwd Avg Bulk Rate": "Fwd Bulk Rate Avg",
    "Bwd Avg Bytes/Bulk": "Bwd Bytes/Bulk Avg",
    "Bwd Avg Packets/Bulk": "Bwd Packet/Bulk Avg",
    "Bwd Avg Bulk Rate": "Bwd Bulk Rate Avg",
    "Init_Win_bytes_forward": "FWD Init Win Bytes",
    "Init_Win_bytes_backward": "Bwd Init Win Bytes",
    "act_data_pkt_fwd": "Fwd Act Data Pkts",
    "min_seg_size_forward": "Fwd Seg Size Min",
    "CWE Flag Count": "CWR Flag Count",
    "Fwd Header Length.1": "Fwd Header Length",
}


def main():
    flow_path = FLOW_CSV.expanduser()

    for path in (MODEL_PATH, flow_path, TRAINING_CSV):
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

    model = joblib.load(MODEL_PATH)
    model_features = list(model.feature_names_in_)

    flows = pd.read_csv(flow_path)
    training = pd.read_csv(TRAINING_CSV)

    # Construct the model input in the exact training feature order.
    mapped = pd.DataFrame(index=flows.index)

    for feature in model_features:
        source = SPECIAL_MAPPINGS.get(feature, feature)

        if source not in flows.columns:
            raise ValueError(f"Missing source column: {source}")

        mapped[feature] = pd.to_numeric(
            flows[source], errors="coerce"
        )

    # Convert training features to numeric values.
    training_features = training[model_features].apply(
        pd.to_numeric, errors="coerce"
    )

    print("\n========== DATASET SUMMARY ==========")
    print(f"Extracted flows: {len(mapped)}")
    print(f"Model features: {len(model_features)}")
    print(f"Training rows: {len(training_features)}")

    # Check missing and infinite values.
    missing_count = int(mapped.isna().sum().sum())
    infinite_count = int(
        np.isinf(mapped.to_numpy(dtype=float)).sum()
    )

    print("\n========== DATA QUALITY ==========")
    print(f"Missing/non-numeric cells: {missing_count}")
    print(f"Infinite cells: {infinite_count}")

    # Check negative values.
    negative_counts = (mapped < 0).sum()
    negative_features = negative_counts[negative_counts > 0]

    print("\n========== NEGATIVE VALUES ==========")
    if negative_features.empty:
        print("No negative feature values found.")
    else:
        for feature, count in negative_features.items():
            print(f"{feature}: {count} negative values")

    # Compare extracted values with training ranges.
    print("\n========== TRAINING RANGE CHECK ==========")

    out_of_range = []

    for feature in model_features:
        train_values = training_features[feature].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        flow_values = mapped[feature].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if train_values.empty or flow_values.empty:
            continue

        train_min = train_values.min()
        train_max = train_values.max()

        outside = (
            (flow_values < train_min) |
            (flow_values > train_max)
        )

        count = int(outside.sum())

        if count:
            out_of_range.append((feature, count, train_min, train_max))

    if not out_of_range:
        print("All extracted values are within training ranges.")
    else:
        for feature, count, train_min, train_max in out_of_range:
            print(
                f"{feature}: {count} values outside range "
                f"[{train_min}, {train_max}]"
            )

    # Confirm the duplicated header-length feature.
    if "Fwd Header Length" in mapped.columns and \
       "Fwd Header Length.1" in mapped.columns:

        duplicate_match = mapped["Fwd Header Length"].equals(
            mapped["Fwd Header Length.1"]
        )

        print("\n========== DUPLICATE FEATURE CHECK ==========")
        print(f"Fwd Header Length columns identical: {duplicate_match}")

    # Check that the constructed input has the correct order.
    print("\n========== MODEL INPUT CHECK ==========")
    print(f"Correct feature order: {list(mapped.columns) == model_features}")
    print(f"Input shape: {mapped.shape}")

    print("\n========== FIRST FIVE FLOWS ==========")
    print(mapped.head().to_string(index=False))

    print("\n========== VALIDATION COMPLETE ==========")


if __name__ == "__main__":
    main()

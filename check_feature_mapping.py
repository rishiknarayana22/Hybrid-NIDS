
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/random_forest_multiclass_v2.joblib")

FLOW_CSV = Path(
    "~/CICFlowMeter/test-output-suspicious/"
    "suspicious_traffic.pcap_Flow.csv"
)

# CICFlowMeter output column names mapped to the model's expected names.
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
    model_path = MODEL_PATH
    flow_path = FLOW_CSV.expanduser()

    # Check that both required files exist.
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path.resolve()}"
        )

    if not flow_path.is_file():
        raise FileNotFoundError(
            f"CICFlowMeter CSV not found: {flow_path}"
        )

    # Load the trained model and extracted flow records.
    model = joblib.load(model_path)
    flows = pd.read_csv(flow_path)

    model_features = list(model.feature_names_in_)
    flow_columns = set(flows.columns)

    print("\n========== FEATURE MAPPING CHECK ==========")
    print(f"Model features expected: {len(model_features)}")
    print(f"CICFlowMeter rows found: {len(flows)}")
    print(f"CICFlowMeter columns found: {len(flows.columns)}")

    missing = []
    mapping_results = []

    for feature in model_features:
        source_column = SPECIAL_MAPPINGS.get(feature, feature)

        if source_column in flow_columns:
            mapping_results.append((feature, source_column))
        else:
            missing.append((feature, source_column))

    print("\n========== MAPPING RESULTS ==========")

    for model_feature, source_column in mapping_results:
        status = "DIRECT" if model_feature == source_column else "RENAMED"
        print(f"[OK] {model_feature} <- {source_column} ({status})")

    if missing:
        print("\n========== MISSING FEATURES ==========")
        for model_feature, expected_source in missing:
            print(
                f"[MISSING] {model_feature} "
                f"(looked for: {expected_source})"
            )

    print("\n========== SUMMARY ==========")
    print(f"Mapped features: {len(mapping_results)}")
    print(f"Missing features: {len(missing)}")

    if len(mapping_results) == len(model_features):
        print("\nSUCCESS: All model features have matching CSV columns.")
    else:
        print("\nWARNING: Feature mapping is incomplete.")

    print("\n========== FLOW CSV PREVIEW ==========")
    print(flows.head(5).to_string(index=False))


if __name__ == "__main__":
    main()

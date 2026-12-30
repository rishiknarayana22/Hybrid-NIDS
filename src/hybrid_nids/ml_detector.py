"""
Machine-learning flow classification for the Hybrid NIDS project.

Reads CICFlowMeter CSV output, maps its columns to the trained
model's 78 expected features, validates the data, and classifies
each network flow using the V2 Random Forest model.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "random_forest_multiclass_v2.joblib"
)


# CICFlowMeter column names that differ from the training dataset.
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


def load_model(model_path=None):
    """Load the trained V2 Random Forest model."""

    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not contain feature_names_in_. "
            "Cannot verify the expected feature order."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Loaded model does not support probability predictions."
        )

    return model


def prepare_flow_features(flow_dataframe, model):
    """
    Convert CICFlowMeter CSV columns into the exact feature
    order expected by the trained model.
    """

    if flow_dataframe.empty:
        raise ValueError("The flow CSV contains no flow records.")

    expected_features = list(model.feature_names_in_)

    mapped_columns = {}

    for feature in expected_features:

        source_column = SPECIAL_MAPPINGS.get(
            feature,
            feature
        )

        if source_column not in flow_dataframe.columns:
            raise ValueError(
                f"Missing required CICFlowMeter column: "
                f"{source_column} (model feature: {feature})"
            )

        mapped_columns[feature] = pd.to_numeric(
            flow_dataframe[source_column],
            errors="coerce"
        )

    feature_dataframe = pd.DataFrame(
        mapped_columns,
        index=flow_dataframe.index
    )

    # Reject missing or non-numeric values.
    if feature_dataframe.isna().any().any():
        invalid_count = int(
            feature_dataframe.isna().sum().sum()
        )

        raise ValueError(
            f"Flow features contain {invalid_count} "
            "missing or non-numeric values."
        )

    # Reject infinite values.
    values = feature_dataframe.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Flow features contain infinite values."
        )

    if list(feature_dataframe.columns) != expected_features:
        raise ValueError(
            "Feature order does not match the trained model."
        )

    return feature_dataframe


def predict_flow_csv(csv_path, model_path=None):
    """
    Classify flows from a CICFlowMeter-generated CSV file.

    Returns:
        list[dict]: Prediction and class probabilities for each flow.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Flow CSV file not found: {csv_path}"
        )

    if not csv_path.is_file():
        raise ValueError(
            f"CSV path is not a file: {csv_path}"
        )

    try:
        flow_dataframe = pd.read_csv(csv_path)
    except Exception as error:
        raise ValueError(
            f"Unable to read flow CSV: {error}"
        ) from error

    if flow_dataframe.empty:
        raise ValueError("The flow CSV is empty.")

    model = load_model(model_path)

    features = prepare_flow_features(
        flow_dataframe,
        model
    )

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)

    class_names = list(model.classes_)

    results = []

    for index, prediction in enumerate(predictions):

        class_probabilities = {
            class_name: round(
                float(probabilities[index][class_index]),
                6
            )
            for class_index, class_name
            in enumerate(class_names)
        }

        confidence = float(
            np.max(probabilities[index])
        )

        destination_port = int(
            features.iloc[index]["Destination Port"]
        )

        results.append({
            "flow_number": index + 1,
            "destination_port": destination_port,
            "predicted_label": str(prediction),
            "confidence": round(confidence, 6),
            "probabilities": class_probabilities,
        })

    return results


import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.hybrid_nids.hybrid_detector import analyze_pcap


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Hybrid NIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Hybrid Network Intrusion Detection System")
st.caption(
    "Network traffic analysis using rule-based detection "
    "and machine learning"
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("NIDS Controls")

st.sidebar.markdown(
    """
    **Detection components**

    - TCP port scan detection
    - High connection rate detection
    - Random Forest ML classification
    - CICFlowMeter flow extraction
    """
)

st.sidebar.info(
    "Upload a PCAP file to start network traffic analysis."
)


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

st.header("Upload Network Capture")

uploaded_file = st.file_uploader(
    "Choose a PCAP file",
    type=["pcap", "cap"],
    help="Upload a network capture file for analysis.",
)

if uploaded_file is not None:

    st.success(f"Selected file: {uploaded_file.name}")

    if st.button("Start Network Analysis", type="primary"):

        try:
            # Save uploaded PCAP temporarily.
            with tempfile.TemporaryDirectory(
                prefix="nids_upload_"
            ) as temporary_directory:

                pcap_path = (
                    Path(temporary_directory)
                    / uploaded_file.name
                )

                pcap_path.write_bytes(
                    uploaded_file.getvalue()
                )

                with st.spinner(
                    "Running CICFlowMeter and analysing traffic..."
                ):
                    results = analyze_pcap(pcap_path)

            st.session_state["nids_results"] = results
            st.session_state["nids_filename"] = uploaded_file.name

            st.success("Network analysis completed!")

        except Exception as error:
            st.error(f"Analysis failed: {error}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "nids_results" in st.session_state:

    results = st.session_state["nids_results"]

    st.divider()
    st.header("Analysis Summary")

    # Main metrics.
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Packets Processed",
        results["packets_processed"],
    )

    col2.metric(
        "Flows Analysed",
        results["flows_processed"],
    )

    col3.metric(
        "Rule-Based Alerts",
        results["rule_based"]["total_alerts"],
    )

    ml_counts = results["machine_learning"]["prediction_counts"]

    attack_predictions = (
        ml_counts.get("PORTSCAN", 0)
        + ml_counts.get("OTHER_ATTACK", 0)
    )

    col4.metric(
        "ML Attack Predictions",
        attack_predictions,
    )

    # --------------------------------------------------
    # RULE-BASED ALERTS
    # --------------------------------------------------

    st.divider()
    st.header("Rule-Based Detection")

    rule_results = results["rule_based"]

    port_alerts = rule_results["port_scan_alerts"]
    rate_alerts = rule_results["high_connection_rate_alerts"]

    if port_alerts or rate_alerts:

        st.warning(
            f"{rule_results['total_alerts']} rule-based alert(s) detected."
        )

        for alert in port_alerts:

            st.error(
                f"PORT SCAN | {alert['severity']}\n\n"
                f"{alert['description']}"
            )

        for alert in rate_alerts:

            st.warning(
                f"HIGH CONNECTION RATE | {alert['severity']}\n\n"
                f"{alert['description']}"
            )

    else:
        st.success("No rule-based alerts detected.")

    # --------------------------------------------------
    # MACHINE LEARNING RESULTS
    # --------------------------------------------------

    st.divider()
    st.header("Machine Learning Classification")

    st.write("Prediction distribution")

    if ml_counts:

        chart_data = pd.DataFrame(
            {
                "Prediction": list(ml_counts.keys()),
                "Flows": list(ml_counts.values()),
            }
        )

        st.bar_chart(
            chart_data.set_index("Prediction")
        )

    else:
        st.info("No ML predictions available.")

    # --------------------------------------------------
    # FLOW-LEVEL PREDICTIONS
    # --------------------------------------------------

    st.subheader("Individual Flow Predictions")

    predictions = results["machine_learning"]["predictions"]

    if predictions:

        prediction_table = pd.DataFrame(predictions)

        # Convert confidence into percentage for display.
        prediction_table["confidence"] = (
            prediction_table["confidence"] * 100
        ).round(2)

        prediction_table = prediction_table.rename(
            columns={
                "flow_number": "Flow",
                "destination_port": "Destination Port",
                "predicted_label": "Prediction",
                "confidence": "Confidence (%)",
            }
        )

        st.dataframe(
            prediction_table[
                [
                    "Flow",
                    "Destination Port",
                    "Prediction",
                    "Confidence (%)",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        # Detailed class probabilities.
        with st.expander("View detailed ML probabilities"):

            probability_rows = []

            for prediction in predictions:

                row = {
                    "Flow": prediction["flow_number"],
                    "Destination Port": (
                        prediction["destination_port"]
                    ),
                }

                for label, probability in (
                    prediction["probabilities"].items()
                ):
                    row[label] = round(
                        probability * 100, 2
                    )

                probability_rows.append(row)

            st.dataframe(
                pd.DataFrame(probability_rows),
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.info("No flow predictions available.")

    # --------------------------------------------------
    # DOWNLOAD REPORT
    # --------------------------------------------------

    st.divider()
    st.header("Export Analysis Report")

    report_json = json.dumps(
        results,
        indent=4,
    )

    st.download_button(
        label="Download JSON Report",
        data=report_json,
        file_name="hybrid_nids_report.json",
        mime="application/json",
    )

    st.caption(
        "ML probabilities are model outputs, not guaranteed "
        "confidence in the actual nature of network traffic."
    )

    st.divider()

    st.caption(
        "Hybrid NIDS | CICFlowMeter + Random Forest + "
        "Rule-Based Detection"
    )

else:

    st.info(
        "Upload a PCAP file and click Start Network Analysis "
        "to view detection results."
    )

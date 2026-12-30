
"""
Hybrid Network Intrusion Detection System.

Combines packet-level rule detection with ML flow classification.
Supports both pre-generated CICFlowMeter CSV files and automatic
PCAP-to-flow extraction.
"""

import os
import subprocess
import tempfile
from pathlib import Path

from .packet_processor import process_pcap
from .detector import (
    detect_port_scans,
    detect_high_connection_rate,
)
from .ml_detector import predict_flow_csv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CICFLOWMETER_HOME = Path.home() / "CICFlowMeter"

CLASSPATH_FILE = Path("/tmp/cicflowmeter-classpath.txt")

NATIVE_LIBRARY_DIR = (
    CICFLOWMETER_HOME
    / "jnetpcap"
    / "linux"
    / "jnetpcap-1.4.r1425"
)

CLI_CLASS = "cic.cs.unb.ca.ifm.Cmd"


def run_cicflowmeter(pcap_path, output_directory, timeout=300):
    """
    Run CICFlowMeter CLI and return its generated flow CSV path.
    """

    pcap_path = Path(pcap_path).resolve()
    output_directory = Path(output_directory).resolve()

    if not pcap_path.exists() or not pcap_path.is_file():
        raise FileNotFoundError(
            f"PCAP file not found: {pcap_path}"
        )

    if not CICFLOWMETER_HOME.is_dir():
        raise FileNotFoundError(
            f"CICFlowMeter directory not found: "
            f"{CICFLOWMETER_HOME}"
        )

    if not CLASSPATH_FILE.is_file():
        raise FileNotFoundError(
            f"CICFlowMeter classpath file not found: "
            f"{CLASSPATH_FILE}. Regenerate it using Maven."
        )

    if not NATIVE_LIBRARY_DIR.is_dir():
        raise FileNotFoundError(
            f"jNetPcap native library directory not found: "
            f"{NATIVE_LIBRARY_DIR}"
        )

    cli_file = (
        CICFLOWMETER_HOME
        / "target"
        / "classes"
        / "cic"
        / "cs"
        / "unb"
        / "ca"
        / "ifm"
        / "Cmd.class"
    )

    if not cli_file.is_file():
        raise FileNotFoundError(
            f"CICFlowMeter CLI class not found: {cli_file}"
        )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    classpath = (
        f"{CICFLOWMETER_HOME / 'target' / 'classes'}:"
        f"{CLASSPATH_FILE.read_text().strip()}"
    )

    environment = os.environ.copy()

    existing_library_path = environment.get(
        "LD_LIBRARY_PATH", ""
    )

    environment["LD_LIBRARY_PATH"] = (
        f"{NATIVE_LIBRARY_DIR}:{existing_library_path}"
    )

    command = [
        "java",
        "--enable-native-access=ALL-UNNAMED",
        f"-Djava.library.path={NATIVE_LIBRARY_DIR}",
        "-cp",
        classpath,
        CLI_CLASS,
        str(pcap_path),
        str(output_directory),
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=str(CICFLOWMETER_HOME),
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"CICFlowMeter timed out after {timeout} seconds."
        ) from error

    except OSError as error:
        raise RuntimeError(
            f"Unable to start CICFlowMeter: {error}"
        ) from error

    if completed.returncode != 0:
        raise RuntimeError(
            "CICFlowMeter execution failed.\n"
            f"Exit code: {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )

    expected_csv = (
        output_directory
        / f"{pcap_path.name}_Flow.csv"
    )

    if not expected_csv.is_file():
        raise RuntimeError(
            "CICFlowMeter completed but the expected CSV "
            f"was not generated: {expected_csv}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )

    return expected_csv


def _analyse_with_flow_csv(
    pcap_path,
    flow_csv_path,
    model_path=None
):
    """Run both detection methods using an existing flow CSV."""

    packet_records = process_pcap(pcap_path)

    port_scan_alerts = detect_port_scans(packet_records)

    connection_rate_alerts = detect_high_connection_rate(
        packet_records
    )

    ml_results = predict_flow_csv(
        flow_csv_path,
        model_path=model_path
    )

    prediction_counts = {}

    for result in ml_results:
        label = result["predicted_label"]

        prediction_counts[label] = (
            prediction_counts.get(label, 0) + 1
        )

    return {
        "pcap_file": str(pcap_path),
        "flow_csv_file": str(flow_csv_path),
        "packets_processed": len(packet_records),
        "flows_processed": len(ml_results),

        "rule_based": {
            "port_scan_alerts": port_scan_alerts,
            "high_connection_rate_alerts": (
                connection_rate_alerts
            ),
            "total_alerts": (
                len(port_scan_alerts)
                + len(connection_rate_alerts)
            ),
        },

        "machine_learning": {
            "predictions": ml_results,
            "prediction_counts": prediction_counts,
        },
    }


def analyze_capture(pcap_path, flow_csv_path, model_path=None):
    """
    Analyse a PCAP using a previously generated flow CSV.
    """

    return _analyse_with_flow_csv(
        Path(pcap_path),
        Path(flow_csv_path),
        model_path=model_path,
    )


def analyze_pcap(pcap_path, model_path=None, timeout=300):
    """
    Automatically extract CICFlowMeter features and analyse a PCAP.

    The generated flow CSV is stored temporarily and automatically
    cleaned up after classification.
    """

    pcap_path = Path(pcap_path).resolve()

    if not pcap_path.exists() or not pcap_path.is_file():
        raise FileNotFoundError(
            f"PCAP file not found: {pcap_path}"
        )

    with tempfile.TemporaryDirectory(
        prefix="hybrid_nids_"
    ) as temporary_directory:

        output_directory = Path(temporary_directory)

        flow_csv_path = run_cicflowmeter(
            pcap_path,
            output_directory,
            timeout=timeout,
        )

        results = _analyse_with_flow_csv(
            pcap_path,
            flow_csv_path,
            model_path=model_path,
        )

        # The temporary CSV is cleaned up when this block exits.
        results["flow_csv_file"] = (
            "Temporary CICFlowMeter CSV (cleaned up after analysis)"
        )

        return results

from collections import defaultdict
from math import isfinite


def _is_valid_timestamp(value):
    """Check whether a timestamp is a finite number."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _is_syn_without_ack(flags):
    """Identify TCP SYN packets that are not SYN-ACK packets."""
    if flags is None:
        return False

    flags = str(flags).upper()

    return "S" in flags and "A" not in flags


def detect_port_scans(records, port_threshold=5):
    """
    Detect possible TCP SYN port scans.

    An alert is generated when a source IP sends SYN packets
    to more than port_threshold unique destination ports
    on the same destination IP.
    """

    if not isinstance(port_threshold, int) or port_threshold < 1:
        raise ValueError("port_threshold must be a positive integer")

    connections = defaultdict(set)

    for record in records:

        if not isinstance(record, dict):
            continue

        if record.get("protocol") != "TCP":
            continue

        if not _is_syn_without_ack(record.get("tcp_flags")):
            continue

        src_ip = record.get("src_ip")
        dst_ip = record.get("dst_ip")
        dst_port = record.get("dst_port")

        if not src_ip or not dst_ip:
            continue

        if (
            not isinstance(dst_port, int)
            or isinstance(dst_port, bool)
            or not 1 <= dst_port <= 65535
        ):
            continue

        connections[(src_ip, dst_ip)].add(dst_port)

    alerts = []

    for (src_ip, dst_ip), ports in connections.items():

        if len(ports) > port_threshold:
            alerts.append({
                "alert_type": "PORT_SCAN",
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "unique_ports": len(ports),
                "severity": "HIGH",
                "description": (
                    f"{src_ip} sent TCP SYN packets to "
                    f"{len(ports)} unique ports on {dst_ip}"
                )
            })

    return alerts


def detect_high_connection_rate(
    records,
    connection_threshold=10,
    time_window=5
):
    """
    Detect high rates of TCP SYN attempts.

    An alert is generated when a source IP sends more than
    connection_threshold SYN packets within time_window seconds.
    """

    if (
        not isinstance(connection_threshold, int)
        or isinstance(connection_threshold, bool)
        or connection_threshold < 1
    ):
        raise ValueError(
            "connection_threshold must be a positive integer"
        )

    if (
        not isinstance(time_window, (int, float))
        or isinstance(time_window, bool)
        or not isfinite(time_window)
        or time_window <= 0
    ):
        raise ValueError("time_window must be a positive finite number")

    syn_packets = defaultdict(list)

    for record in records:

        if not isinstance(record, dict):
            continue

        if record.get("protocol") != "TCP":
            continue

        if not _is_syn_without_ack(record.get("tcp_flags")):
            continue

        src_ip = record.get("src_ip")
        timestamp = record.get("timestamp")

        if not src_ip or not _is_valid_timestamp(timestamp):
            continue

        syn_packets[src_ip].append(float(timestamp))

    alerts = []

    for src_ip, timestamps in syn_packets.items():

        timestamps.sort()
        left = 0

        for right in range(len(timestamps)):

            while (
                timestamps[right] - timestamps[left]
                > time_window
            ):
                left += 1

            count = right - left + 1

            if count > connection_threshold:
                alerts.append({
                    "alert_type": "HIGH_CONNECTION_RATE",
                    "src_ip": src_ip,
                    "dst_ip": None,
                    "connection_count": count,
                    "time_window": time_window,
                    "severity": "MEDIUM",
                    "description": (
                        f"{src_ip} sent {count} TCP SYN packets "
                        f"within {time_window} seconds"
                    )
                })

                break

    return alerts

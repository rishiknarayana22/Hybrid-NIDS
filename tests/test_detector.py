from hybrid_nids.detector import (
    detect_port_scans,
    detect_high_connection_rate,
)


def test_detect_port_scan():
    records = []

    for port in range(20, 27):
        records.append({
            "timestamp": 1700000000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000,
            "dst_port": port,
            "tcp_flags": "S",
            "packet_length": 54,
        })

    alerts = detect_port_scans(records, port_threshold=5)

    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "PORT_SCAN"
    assert alerts[0]["unique_ports"] == 7


def test_ignore_normal_port_activity():
    records = [
        {
            "timestamp": 1700000000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000,
            "dst_port": 80,
            "tcp_flags": "S",
            "packet_length": 54,
        }
    ]

    alerts = detect_port_scans(records, port_threshold=5)

    assert alerts == []


def test_detect_high_connection_rate():
    records = []

    for second in range(12):
        records.append({
            "timestamp": 1700000000.0 + second * 0.2,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000 + second,
            "dst_port": 80,
            "tcp_flags": "S",
            "packet_length": 54,
        })

    alerts = detect_high_connection_rate(
        records,
        connection_threshold=10,
        time_window=5,
    )

    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "HIGH_CONNECTION_RATE"
    assert alerts[0]["connection_count"] == 11


def test_ignore_normal_connection_rate():
    records = [
        {
            "timestamp": 1700000000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000,
            "dst_port": 80,
            "tcp_flags": "S",
            "packet_length": 54,
        },
        {
            "timestamp": 1700000002.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50001,
            "dst_port": 80,
            "tcp_flags": "S",
            "packet_length": 54,
        },
    ]

    alerts = detect_high_connection_rate(
        records,
        connection_threshold=10,
        time_window=5,
    )

    assert alerts == []
def test_port_scan_ignores_ack_packets():
    records = []

    for port in range(20, 30):
        records.append({
            "timestamp": 1700000000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000,
            "dst_port": port,
            "tcp_flags": "A",
            "packet_length": 54,
        })

    alerts = detect_port_scans(records, port_threshold=5)

    assert alerts == []


def test_port_scan_ignores_syn_ack_packets():
    records = []

    for port in range(20, 30):
        records.append({
            "timestamp": 1700000000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000,
            "dst_port": port,
            "tcp_flags": "SA",
            "packet_length": 54,
        })

    alerts = detect_port_scans(records, port_threshold=5)

    assert alerts == []


def test_port_scan_ignores_invalid_ports():
    records = [
        {
            "timestamp": 1700000000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000,
            "dst_port": 70000,
            "tcp_flags": "S",
            "packet_length": 54,
        }
    ]

    alerts = detect_port_scans(records, port_threshold=0 + 1)

    assert alerts == []


def test_connection_rate_ignores_syn_ack():
    records = []

    for second in range(15):
        records.append({
            "timestamp": 1700000000.0 + second * 0.1,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "protocol": "TCP",
            "src_port": 50000 + second,
            "dst_port": 80,
            "tcp_flags": "SA",
            "packet_length": 54,
        })

    alerts = detect_high_connection_rate(
        records,
        connection_threshold=10,
        time_window=5,
    )

    assert alerts == []


def test_invalid_time_window():
    import pytest

    with pytest.raises(ValueError):
        detect_high_connection_rate(
            [],
            connection_threshold=10,
            time_window=0,
        )


def test_invalid_port_threshold():
    import pytest

    with pytest.raises(ValueError):
        detect_port_scans([], port_threshold=0)

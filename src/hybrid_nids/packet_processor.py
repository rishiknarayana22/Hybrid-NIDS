
from pathlib import Path

from scapy.all import rdpcap, IP, TCP, UDP, ICMP


def process_pcap(pcap_path):
    """
    Read a PCAP file and extract structured information
    from its IPv4 packets.

    Returns:
        list[dict]: Extracted packet records.
    """

    pcap_path = Path(pcap_path)

    if not pcap_path.exists():
        raise FileNotFoundError(
            f"PCAP file not found: {pcap_path}"
        )

    if not pcap_path.is_file():
        raise ValueError(
            f"PCAP path is not a file: {pcap_path}"
        )

    try:
        packets = rdpcap(str(pcap_path))
    except Exception as error:
        raise ValueError(
            f"Unable to read PCAP file: {error}"
        ) from error

    records = []

    for packet in packets:

        # Ignore packets without an IPv4 layer
        if IP not in packet:
            continue

        ip_layer = packet[IP]

        record = {
            "timestamp": float(packet.time),
            "src_ip": ip_layer.src,
            "dst_ip": ip_layer.dst,
            "protocol": "OTHER",
            "src_port": None,
            "dst_port": None,
            "tcp_flags": None,
            "packet_length": len(packet),
        }

        if TCP in packet:
            tcp_layer = packet[TCP]

            record["protocol"] = "TCP"
            record["src_port"] = int(tcp_layer.sport)
            record["dst_port"] = int(tcp_layer.dport)
            record["tcp_flags"] = str(tcp_layer.flags)

        elif UDP in packet:
            udp_layer = packet[UDP]

            record["protocol"] = "UDP"
            record["src_port"] = int(udp_layer.sport)
            record["dst_port"] = int(udp_layer.dport)

        elif ICMP in packet:
            record["protocol"] = "ICMP"

        else:
            record["protocol"] = f"IP-{ip_layer.proto}"

        records.append(record)

    return records

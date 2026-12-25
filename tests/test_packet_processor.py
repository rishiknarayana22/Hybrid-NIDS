
import pytest

from scapy.all import Ether, IP, TCP, UDP, ICMP, ARP, wrpcap

from src.hybrid_nids.packet_processor import process_pcap


def test_process_tcp_packet(tmp_path):
    """Check extraction of TCP packet information."""

    pcap_file = tmp_path / "tcp.pcap"

    packet = (
        Ether()
        / IP(src="192.168.1.10", dst="192.168.1.20")
        / TCP(sport=51515, dport=80, flags="S")
    )

    wrpcap(str(pcap_file), [packet])

    records = process_pcap(pcap_file)

    assert len(records) == 1
    assert records[0]["protocol"] == "TCP"
    assert records[0]["src_ip"] == "192.168.1.10"
    assert records[0]["dst_ip"] == "192.168.1.20"
    assert records[0]["src_port"] == 51515
    assert records[0]["dst_port"] == 80
    assert records[0]["tcp_flags"] == "S"


def test_process_udp_packet(tmp_path):
    """Check extraction of UDP packet information."""

    pcap_file = tmp_path / "udp.pcap"

    packet = (
        Ether()
        / IP(src="192.168.1.10", dst="192.168.1.30")
        / UDP(sport=53000, dport=53)
    )

    wrpcap(str(pcap_file), [packet])

    records = process_pcap(pcap_file)

    assert len(records) == 1
    assert records[0]["protocol"] == "UDP"
    assert records[0]["src_port"] == 53000
    assert records[0]["dst_port"] == 53
    assert records[0]["tcp_flags"] is None


def test_process_icmp_packet(tmp_path):
    """Check extraction of ICMP packet information."""

    pcap_file = tmp_path / "icmp.pcap"

    packet = (
        Ether()
        / IP(src="192.168.1.10", dst="192.168.1.20")
        / ICMP()
    )

    wrpcap(str(pcap_file), [packet])

    records = process_pcap(pcap_file)

    assert len(records) == 1
    assert records[0]["protocol"] == "ICMP"
    assert records[0]["src_port"] is None
    assert records[0]["dst_port"] is None


def test_missing_pcap_file():
    """Check handling of a nonexistent file."""

    with pytest.raises(FileNotFoundError):
        process_pcap("does_not_exist.pcap")


def test_directory_instead_of_file(tmp_path):
    """Check handling of a directory path."""

    with pytest.raises(ValueError, match="not a file"):
        process_pcap(tmp_path)


def test_empty_pcap(tmp_path):
    """An empty valid PCAP should return an empty list."""

    pcap_file = tmp_path / "empty.pcap"
    wrpcap(str(pcap_file), [])

    records = process_pcap(pcap_file)

    assert records == []


def test_non_ip_packet_is_skipped(tmp_path):
    """Packets without an IPv4 layer should be ignored."""

    pcap_file = tmp_path / "arp.pcap"

    packet = Ether() / ARP(
        op=1,
        hwsrc="02:00:00:00:00:10",
        psrc="192.168.1.10",
        hwdst="00:00:00:00:00:00",
        pdst="192.168.1.20"
    )

    wrpcap(str(pcap_file), [packet])

    records = process_pcap(pcap_file)

    assert records == []


def test_timestamp_and_packet_length(tmp_path):
    """Check timestamp and packet length extraction."""

    pcap_file = tmp_path / "timestamp.pcap"

    packet = (
        Ether()
        / IP(src="192.168.1.10", dst="192.168.1.20")
        / TCP(sport=12345, dport=443)
    )

    packet.time = 1700000000.0

    wrpcap(str(pcap_file), [packet])

    records = process_pcap(pcap_file)

    assert records[0]["timestamp"] == 1700000000.0
    assert records[0]["packet_length"] == len(packet)

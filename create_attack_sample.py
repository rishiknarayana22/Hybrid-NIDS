
from pathlib import Path

from scapy.all import Ether, IP, TCP, UDP, ICMP, wrpcap


OUTPUT_FILE = Path("data/samples/suspicious_traffic.pcap")

packets = []

source_ip = "192.168.1.100"
target_ip = "192.168.1.200"

source_mac = "02:00:00:00:00:10"
target_mac = "02:00:00:00:00:20"

base_time = 1700000100.0


def add_packet(packet, timestamp):
    packet.time = timestamp
    packets.append(packet)


# ------------------------------------------------
# 1. Simulated TCP SYN port scan
# ------------------------------------------------

scan_ports = [21, 22, 23, 25, 53, 80, 443, 3306]

for index, port in enumerate(scan_ports):
    source_port = 40000 + index
    timestamp = base_time + index * 0.2

    # Scanner sends SYN
    syn = (
        Ether(src=source_mac, dst=target_mac)
        / IP(src=source_ip, dst=target_ip)
        / TCP(
            sport=source_port,
            dport=port,
            flags="S",
            seq=1000 + index,
        )
    )
    add_packet(syn, timestamp)

    # Target responds with RST-ACK.
    # This represents a closed-port response.
    rst_ack = (
        Ether(src=target_mac, dst=source_mac)
        / IP(src=target_ip, dst=source_ip)
        / TCP(
            sport=port,
            dport=source_port,
            flags="RA",
            seq=2000 + index,
            ack=1001 + index,
        )
    )
    add_packet(rst_ack, timestamp + 0.02)


# ------------------------------------------------
# 2. Simulated high-rate TCP SYN connection attempts
# ------------------------------------------------

for index in range(15):
    source_port = 41000 + index
    timestamp = base_time + 3 + index * 0.1

    syn = (
        Ether(src=source_mac, dst=target_mac)
        / IP(src=source_ip, dst=target_ip)
        / TCP(
            sport=source_port,
            dport=8080,
            flags="S",
            seq=3000 + index,
        )
    )
    add_packet(syn, timestamp)

    # Target sends RST-ACK response
    rst_ack = (
        Ether(src=target_mac, dst=source_mac)
        / IP(src=target_ip, dst=source_ip)
        / TCP(
            sport=8080,
            dport=source_port,
            flags="RA",
            seq=4000 + index,
            ack=3001 + index,
        )
    )
    add_packet(rst_ack, timestamp + 0.02)


# ------------------------------------------------
# 3. Normal UDP request and response
# ------------------------------------------------

udp_request = (
    Ether(src=source_mac, dst=target_mac)
    / IP(src=source_ip, dst=target_ip)
    / UDP(sport=53000, dport=53)
    / b"synthetic-dns-request"
)

udp_response = (
    Ether(src=target_mac, dst=source_mac)
    / IP(src=target_ip, dst=source_ip)
    / UDP(sport=53, dport=53000)
    / b"synthetic-dns-response"
)

add_packet(udp_request, base_time + 6)
add_packet(udp_response, base_time + 6.05)


# ------------------------------------------------
# 4. Normal ICMP echo request and reply
# ------------------------------------------------

icmp_request = (
    Ether(src=source_mac, dst=target_mac)
    / IP(src=source_ip, dst=target_ip)
    / ICMP(type=8, code=0, id=1234, seq=1)
)

icmp_reply = (
    Ether(src=target_mac, dst=source_mac)
    / IP(src=target_ip, dst=source_ip)
    / ICMP(type=0, code=0, id=1234, seq=1)
)

add_packet(icmp_request, base_time + 7)
add_packet(icmp_reply, base_time + 7.05)


# ------------------------------------------------
# 5. Sort and save PCAP
# ------------------------------------------------

packets.sort(key=lambda packet: float(packet.time))

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
wrpcap(str(OUTPUT_FILE), packets)

print("Synthetic suspicious traffic PCAP created.")
print(f"Output file: {OUTPUT_FILE}")
print(f"Total packets: {len(packets)}")
print("TCP scan ports:", scan_ports)
print("High-rate SYN attempts: 15")
print("UDP packets: 2")
print("ICMP packets: 2")

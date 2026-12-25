from pathlib import Path

from scapy.all import Ether, IP, TCP, UDP, ICMP, wrpcap


OUTPUT_FILE = Path("data/samples/suspicious_traffic.pcap")

packets = []

# Synthetic source and destination addresses
source_ip = "192.168.1.100"
target_ip = "192.168.1.200"

source_mac = "02:00:00:00:00:10"
target_mac = "02:00:00:00:00:20"

base_time = 1700000100.0


def add_packet(packet, timestamp):
    packet.time = timestamp
    packets.append(packet)


# ------------------------------------------------
# 1. Simulate a TCP SYN port scan
# ------------------------------------------------

scan_ports = [21, 22, 23, 25, 53, 80, 443, 3306]

for index, port in enumerate(scan_ports):

    packet = (
        Ether(src=source_mac, dst=target_mac)
        / IP(src=source_ip, dst=target_ip)
        / TCP(
            sport=40000 + index,
            dport=port,
            flags="S"
        )
    )

    add_packet(packet, base_time + index * 0.1)


# ------------------------------------------------
# 2. Simulate a high TCP SYN connection rate
# ------------------------------------------------

for index in range(15):

    packet = (
        Ether(src=source_mac, dst=target_mac)
        / IP(src=source_ip, dst=target_ip)
        / TCP(
            sport=41000 + index,
            dport=8080,
            flags="S"
        )
    )

    add_packet(packet, base_time + 2 + index * 0.1)


# ------------------------------------------------
# 3. Add normal UDP traffic
# ------------------------------------------------

udp_packet = (
    Ether(src=source_mac, dst=target_mac)
    / IP(src=source_ip, dst=target_ip)
    / UDP(sport=53000, dport=53)
)

add_packet(udp_packet, base_time + 5)


# ------------------------------------------------
# 4. Add normal ICMP traffic
# ------------------------------------------------

icmp_packet = (
    Ether(src=source_mac, dst=target_mac)
    / IP(src=source_ip, dst=target_ip)
    / ICMP(type=8)
)

add_packet(icmp_packet, base_time + 6)


# Sort packets by timestamp
packets.sort(key=lambda packet: float(packet.time))

# Save the synthetic PCAP
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

wrpcap(str(OUTPUT_FILE), packets)

print("Synthetic suspicious traffic PCAP created.")
print(f"Output file: {OUTPUT_FILE}")
print(f"Total packets: {len(packets)}")

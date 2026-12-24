
from scapy.all import Ether, IP, TCP, UDP, ICMP, wrpcap
from pathlib import Path

output_dir = Path("data/samples")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "sample_traffic.pcap"

mac_a = "02:00:00:00:00:10"
mac_b = "02:00:00:00:00:20"
mac_c = "02:00:00:00:00:30"

packets = [
    # TCP SYN
    Ether(src=mac_a, dst=mac_b) /
    IP(src="192.168.1.10", dst="192.168.1.20") /
    TCP(sport=51515, dport=80, flags="S"),

    # TCP SYN-ACK
    Ether(src=mac_b, dst=mac_a) /
    IP(src="192.168.1.20", dst="192.168.1.10") /
    TCP(sport=80, dport=51515, flags="SA"),

    # TCP ACK
    Ether(src=mac_a, dst=mac_b) /
    IP(src="192.168.1.10", dst="192.168.1.20") /
    TCP(sport=51515, dport=80, flags="A"),

    # TCP FIN
    Ether(src=mac_a, dst=mac_b) /
    IP(src="192.168.1.10", dst="192.168.1.20") /
    TCP(sport=51515, dport=80, flags="FA"),

    # UDP
    Ether(src=mac_a, dst=mac_c) /
    IP(src="192.168.1.10", dst="192.168.1.30") /
    UDP(sport=53000, dport=53),

    # ICMP
    Ether(src=mac_a, dst=mac_b) /
    IP(src="192.168.1.10", dst="192.168.1.20") /
    ICMP(type=8, code=0),
]

# Assign synthetic timestamps, one second apart
start_time = 1700000000

for index, packet in enumerate(packets):
    packet.time = start_time + index

wrpcap(str(output_file), packets)

print(f"PCAP created: {output_file}")
print(f"Total packets: {len(packets)}")


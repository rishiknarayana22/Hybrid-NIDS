from hybrid_nids.packet_processor import process_pcap
from hybrid_nids.detector import (
    detect_port_scans,
    detect_high_connection_rate,
)

PCAP_FILE = "data/samples/suspicious_traffic.pcap"

# Step 1: Read packets from the PCAP
records = process_pcap(PCAP_FILE)

print(f"\nTotal packets processed: {len(records)}")

# Step 2: Run port scan detection
port_alerts = detect_port_scans(
    records,
    port_threshold=5,
)

# Step 3: Run connection rate detection
rate_alerts = detect_high_connection_rate(
    records,
    connection_threshold=10,
    time_window=5,
)

# Step 4: Display results
print("\n--- PORT SCAN ALERTS ---")

if port_alerts:
    for alert in port_alerts:
        print(alert)
else:
    print("No port scan detected.")

print("\n--- CONNECTION RATE ALERTS ---")

if rate_alerts:
    for alert in rate_alerts:
        print(alert)
else:
    print("No high connection rate detected.")

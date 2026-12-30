# Hybrid Network Intrusion Detection System (NIDS)

A Python-based network intrusion detection system that combines rule-based detection and machine learning to analyse network traffic from PCAP files.

## Overview

The system uses two detection approaches:

- **Rule-Based Detection:** Identifies possible TCP SYN port scans and unusually high TCP SYN connection rates.
- **Machine Learning:** Uses a Random Forest model trained on CIC-IDS2017 flow features to classify network flows.

PCAP files are processed using Scapy and CICFlowMeter. Results are presented through an interactive Streamlit dashboard.

## Features

- PCAP file analysis through a Streamlit dashboard.
- Packet processing using Scapy.
- Flow feature extraction using CICFlowMeter.
- TCP SYN port scan detection.
- High TCP SYN connection rate detection.
- ML-based classification into BENIGN, PORTSCAN and OTHER_ATTACK.
- Flow-level prediction probabilities.
- JSON report export.

## Architecture

```text
              PCAP File
                  |
        +---------+---------+
        |                   |
   Scapy Processing    CICFlowMeter
        |                   |
   Rule Detection      Random Forest
        |                   |
        +---------+---------+
                  |
           Analysis Results
                  |
          Streamlit Dashboard
                  |
             JSON Report
```

## Technologies Used

- Python
- Scapy
- CICFlowMeter
- Scikit-learn
- Random Forest
- Pandas and NumPy
- Streamlit
- Pytest
- Java and Maven

## Machine Learning

**Dataset:** [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

The V2 Random Forest model uses 78 CICFlowMeter features and classifies traffic into three categories:

- BENIGN
- PORTSCAN
- OTHER_ATTACK

**Held-out test accuracy: 99.88%**

The evaluation used a group-aware stratified split with zero overlapping feature groups between training and testing. This result applies to the prepared dataset and does not guarantee real-world detection accuracy.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/rishiknarayana22/hybrid-nids.git
cd hybrid-nids
```

### 2. Set up Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Set up CICFlowMeter

The project requires Java, Maven and a separately configured CICFlowMeter installation. The integration expects it at `~/CICFlowMeter`, with its compiled classes, classpath file and jNetPcap native libraries configured.

See the CICFlowMeter repository for its source and build instructions.

### 4. Run the dashboard

```bash
streamlit run app.py
```

Upload a PCAP file through the dashboard to analyse it.

## Testing

Generate sample traffic:

```bash
python create_sample.py
python create_attack_sample.py
```

Run automated tests:

```bash
python -m pytest -v
```

**Test status:** 18 automated tests passed.

## Limitations

- Current rule-based detection focuses on TCP SYN port scans and high connection rates.
- Synthetic suspicious traffic triggered rule-based alerts, but the ML model classified its generated flows as BENIGN.
- Model performance on CIC-IDS2017 does not guarantee generalisation to unseen network environments.
- The project is an educational prototype, not a production-ready IDS.

## Future Improvements

- Add more attack detection rules.
- Improve ML performance on unseen traffic.
- Add real-time traffic monitoring.
- Expand dashboard visualisation and reporting.

## Disclaimer

Developed for educational and cybersecurity research purposes. Only analyse networks and systems for which you have permission.

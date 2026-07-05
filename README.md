# 👁️ CipherSight — Encrypted Network Traffic Silhouette Classifier

CipherSight is a real-time network traffic classification system that identifies active applications (Streaming, Video Calls, Downloads, Browsing, Gaming, and Malware Beaconing) **without ever decrypting or inspecting packet payloads**. 

By treating network connections (flows) as a **time-series silhouette of packets** (analyzing size, direction, and inter-arrival timing patterns), the system achieves state-of-the-art accuracy even when users are behind a **VPN** or using **TLS 1.3 / QUIC** encryption.

---

## 🚀 Key Features

* **Zero Decryption Required**: Preserves user privacy. Works on TLS 1.3 / QUIC encrypted streams by looking strictly at metadata.
* **VPN Silhouetting Capability**: Trained specifically to recognize application signatures (like YouTube or file downloads) even when they are wrapped inside an encrypted VPN tunnel.
* **1D-CNN Sequence Classifier (PyTorch)**: Analyzes the raw sequence signature of the first 50 packets of a connection to classify traffic early (within the first 1-2 seconds).
* **Multi-Model Dashboard**: Real-time Streamlit interface that lets users dynamically toggle between three models:
  1. **Public Random Forest (VPN-Ready)**: Trained on 60k benchmark flows.
  2. **1D-CNN Sequence Model**: Trained on local augmented Wi-Fi traffic.
  3. **Local Random Forest**: Baseline model.
* **Real-time Capture & Preprocessing**: Powered by Scapy to reconstruct IP/port 5-tuple flows, compute advanced forward/backward inter-arrival times, and output classifications instantly.

---

## 📊 Model Performance & Achievements

We trained and validated our models on **real network traffic** captured from a physical Windows Wi-Fi adapter (105,495 raw packets / 276 flows) as well as the standard **CIC-VPN2016** public benchmark dataset:

| Model | Accuracy | Dataset Size | Features Analyzed | Target Classes |
| :--- | :---: | :---: | :--- | :--- |
| **Public Random Forest (VPN-Ready)** | **93.24%** | 60,000 flows (CIC-VPN2016) | 15 advanced time-series statistics (fiat/biat rates, active/idle time windows) | Browsing, VoIP, File Transfer, P2P, Chat, Mail, Streaming |
| **1D-CNN Sequence Model (PyTorch)** | **91.31%** | 8,556 flows (Augmented) | Raw time-series sequences `[size, direction, inter-arrival time]` of the first 50 packets | Streaming, Video Call, File Download, Web Browsing, Idle |
| **Local Random Forest (Baseline)** | **69.88%** | 276 flows (Local) | 10 aggregate flow features (total bytes, duration, average sizes) | Streaming, Video Call, File Download, Web Browsing, Idle |

### 💡 Solving the VPN Challenge (Data Augmentation)
Deep Learning models are notoriously data-hungry. To prevent overfitting on our local traffic (276 flows) and teach the model to see through VPN encryption, we implemented a **Generative Data Augmentation Pipeline**:
* **VPN Encapsulation Overhead**: Added 60-80 byte overhead to sizes to mimic VPN headers.
* **VPN Routing Delay & Jitter**: Added 20-80ms routing delays and timing fluctuations to IATs.
* **Packet Loss**: Simulates real-world drops by randomly zeroing out packets in the sequences.
* **Result**: Expanded the dataset to 8,556 flows, boosting validation accuracy from **57.8% to 91.31%** with zero overfitting.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **Deep Learning Engine** | PyTorch (1D-CNN Architecture) |
| **Classical ML Baseline** | Scikit-Learn (Random Forest) |
| **Sniffing Engine** | Scapy (Live socket capturing) |
| **Data Processing** | Pandas, NumPy |
| **Interactive Dashboard** | Streamlit, Plotly |

---

## ⚙️ Quick Start

### 1. Install Dependencies
Ensure you have Python installed, then run:
```bash
pip install -r requirements.txt
```
*Note: To capture live network traffic, you must install [Wireshark / Npcap](https://www.wireshark.org/#download).*

### 2. Discover Your Active Network Adapter
Scan your Windows interfaces to find which card is active:
```bash
python src/find_active_iface.py
```

### 3. Collect Real Data (Requires Administrator)
Open an Administrator PowerShell/CMD window and record your own traffic (e.g. streaming, web browsing) to build a custom dataset:
```powershell
python src/capture_data.py streaming 60
python src/capture_data.py web_browsing 60
```

### 4. Process and Augment
Group raw packet captures into flows and multiply the sequences to train the CNN:
```bash
# Group packets into flow statistics & sequence arrays
python src/preprocess.py

# Expand dataset with VPN mutations & jitter
python src/augment_data.py
```

### 5. Train the Classifiers
Train the machine learning models:
```bash
# Train local baseline model
python src/train_baseline.py

# Train public benchmark model (requires downloading consolidated_traffic_data.csv)
python src/train_baseline_public.py

# Train PyTorch 1D-CNN sequence model
python src/train_dl.py
```

### 6. Launch the Dashboard
Start the dashboard to visualize predictions on live or simulated traffic:
```bash
streamlit run src/dashboard.py
```

---

## 📐 Project Structure

```
CipherSight/
├── data/
│   ├── raw/                 # Raw packet CSV logs (real_packets.csv, synthetic_packets.csv)
│   ├── processed/           # Reconstructed flow datasets (agg/seq formats)
│   └── consolidated_traffic_data.csv  # 12MB processed CIC-VPN2016 public benchmark file
├── models/                  # Saved models & label encoders
├── src/
│   ├── capture.py           # Live packet capture callbacks & interfaces
│   ├── find_active_iface.py # Active network interface scanner
│   ├── capture_data.py      # Real-world traffic logging tool
│   ├── preprocess.py        # Flow grouping & feature extraction
│   ├── augment_data.py      # VPN sequence augmentation script
│   ├── model.py             # 1D-CNN PyTorch model class
│   ├── train_baseline.py    # Local RF training pipeline
│   ├── train_baseline_public.py  # Public RF training pipeline
│   ├── train_dl.py          # PyTorch CNN training pipeline
│   ├── inference.py         # Live flow tracking & multi-model prediction engine
│   └── dashboard.py         # Streamlit dashboard
├── requirements.txt         # Dependencies list
└── README.md                # Documentation
```

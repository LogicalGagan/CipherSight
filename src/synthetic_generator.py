import os
import random
import numpy as np
import pandas as pd

# Define classes and labels
CLASSES = {
    0: "streaming",
    1: "video_call",
    2: "file_download",
    3: "web_browsing",
    4: "gaming",
    5: "beaconing",
    6: "idle"
}

def generate_flow_packets(label, flow_id, base_time=0.0):
    """
    Generates a sequence of packets for a single flow according to its traffic class.
    Each packet has: (timestamp, size, direction)
    direction: +1 for upload (client -> server), -1 for download (server -> client)
    """
    packets = []
    curr_time = base_time
    
    # Establish a fake connection handshake first (always same pattern: SYN, SYN-ACK, ACK)
    # 1. Client SYN (size ~64, dir +1)
    packets.append((curr_time, 64, 1))
    curr_time += random.uniform(0.01, 0.03)
    # 2. Server SYN-ACK (size ~64, dir -1)
    packets.append((curr_time, 64, -1))
    curr_time += random.uniform(0.01, 0.03)
    # 3. Client ACK (size ~54, dir +1)
    packets.append((curr_time, 54, 1))
    curr_time += random.uniform(0.005, 0.02)
    
    # Generate traffic based on label
    if label == "streaming":
        # Video streaming: Bursty, large packets, mostly download
        # Simulate 3 bursts of buffering
        for burst in range(3):
            # Burst start
            burst_len = random.randint(30, 45)
            for _ in range(burst_len):
                size = random.randint(1300, 1450)
                direction = -1 if random.random() < 0.95 else 1
                iat = random.uniform(0.001, 0.01) # fast inter-arrival
                curr_time += iat
                packets.append((curr_time, size, direction))
            
            # Idle/watching period (buffering pause)
            curr_time += random.uniform(4.0, 7.0)
            
    elif label == "video_call":
        # Video Call: Symmetric, steady stream of small-medium packets
        # Generate 100 packets at regular frame intervals
        for _ in range(100):
            # Send upload packet (audio/video frame)
            size_up = random.randint(200, 600)
            iat = random.uniform(0.02, 0.04) # steady 20-40ms
            curr_time += iat
            packets.append((curr_time, size_up, 1))
            
            # Send download packet
            size_down = random.randint(200, 600)
            curr_time += random.uniform(0.001, 0.005) # received quickly after
            packets.append((curr_time, size_down, -1))
            
    elif label == "file_download":
        # File Download: Continuous stream of large download packets
        for _ in range(120):
            size = random.randint(1400, 1460)
            direction = -1 if random.random() < 0.98 else 1
            iat = random.uniform(0.0005, 0.003) # extremely fast
            curr_time += iat
            packets.append((curr_time, size, direction))
            
    elif label == "web_browsing":
        # Web Browsing: Bursty request/response followed by long think-time
        # Loop over 3 page loads
        for page in range(3):
            # Page load: client requests, server sends HTML, CSS, JS, images
            # Request
            packets.append((curr_time + 0.01, random.randint(300, 800), 1))
            curr_time += 0.05
            
            # Response bursts
            num_packets = random.randint(15, 30)
            for _ in range(num_packets):
                size = random.choice([64, 512, 1400, 1400, 1400])
                direction = -1 if random.random() < 0.85 else 1
                iat = random.uniform(0.005, 0.05)
                curr_time += iat
                packets.append((curr_time, size, direction))
            
            # Think time (user reading)
            curr_time += random.uniform(8.0, 15.0)
            
    elif label == "gaming":
        # Online Gaming: Highly frequent, symmetric, tiny packets
        for _ in range(120):
            # Upload state/action
            curr_time += random.uniform(0.015, 0.025) # strict 20ms ticks
            packets.append((curr_time, random.randint(60, 120), 1))
            
            # Download update
            curr_time += random.uniform(0.005, 0.01)
            packets.append((curr_time, random.randint(60, 180), -1))
            
    elif label == "beaconing":
        # Malware Beaconing: Suspiciously periodic, tiny packets
        # Send a beacon ping every 10 seconds (scaled down for faster generation)
        for beacon_idx in range(5):
            curr_time += 10.0 # strict 10 second interval
            # Outbound ping
            packets.append((curr_time, random.randint(80, 120), 1))
            # Inbound response
            curr_time += random.uniform(0.05, 0.1)
            packets.append((curr_time, random.randint(80, 150), -1))
            
    elif label == "idle":
        # Idle/Background noise: Sparse, random sizes and times
        for _ in range(15):
            curr_time += random.uniform(2.0, 10.0)
            size = random.randint(64, 512)
            direction = random.choice([1, -1])
            packets.append((curr_time, size, direction))
            
    return packets

def generate_dataset(num_flows_per_class=30, output_path="data/raw/synthetic_packets.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    all_packets = []
    
    # We will generate a standard set of IPs and ports to mock 5-tuples
    client_ip = "192.168.1.50"
    
    flow_counter = 0
    for class_id, label in CLASSES.items():
        print(f"Generating {num_flows_per_class} flows for class: {label}...")
        for flow_idx in range(num_flows_per_class):
            server_ip = f"10.0.0.{class_id * 10 + flow_idx + 1}"
            sport = random.randint(49152, 65535)
            dport = 443 if label != "gaming" else 30000
            proto = "TCP" if label in ["streaming", "file_download", "web_browsing", "beaconing"] else "UDP"
            
            # Reconstruct unique flow identifier
            flow_key = f"{client_ip}:{sport}->{server_ip}:{dport}_{proto}"
            
            # Stagger the start time of the flows randomly
            base_time = random.uniform(0.0, 300.0)
            
            flow_packets = generate_flow_packets(label, flow_key, base_time)
            
            for t, sz, dir_val in flow_packets:
                all_packets.append({
                    "timestamp": t,
                    "src_ip": client_ip if dir_val == 1 else server_ip,
                    "dst_ip": server_ip if dir_val == 1 else client_ip,
                    "src_port": sport if dir_val == 1 else dport,
                    "dst_port": dport if dir_val == 1 else sport,
                    "protocol": proto,
                    "size": sz,
                    "direction": dir_val,
                    "flow_id": flow_key,
                    "label": label
                })
                
    df = pd.DataFrame(all_packets)
    # Sort packets globally by timestamp to simulate real capture order
    df = df.sort_values(by="timestamp").reset_index(drop=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated! Total packets: {len(df)}. Saved to {output_path}")

if __name__ == "__main__":
    generate_dataset()

import os
import sys
import pandas as pd
from scapy.all import sniff
from capture import packet_callback

# Active interface we detected
ACTIVE_IFACE = r"\Device\NPF_{024FEABC-2E45-4FB1-ABCC-945F2C4E0385}"

def capture_activity(label, duration=60, output_path="data/raw/real_packets.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print("=" * 60)
    print(f"CAPTURING REAL TRAFFIC FOR CLASS: {label.upper()}")
    print(f"Duration: {duration} seconds")
    print(f"Interface: {ACTIVE_IFACE}")
    print("-" * 60)
    print(f"Please START doing the activity '{label}' NOW (e.g., load Netflix, browse web, start call)...")
    print("Capturing will begin in 3 seconds. Get ready!")
    print("=" * 60)
    
    import time
    time.sleep(3)
    
    print("▶️ CAPTURING STARTED...")
    packet_list = []
    
    # Callback wrapping packet_callback but injecting the label
    def custom_callback(pkt):
        pkts = []
        packet_callback(pkt, pkts)
        if pkts:
            pkt_info = pkts[0]
            pkt_info["label"] = label
            packet_list.append(pkt_info)
            
    try:
        sniff(
            iface=ACTIVE_IFACE,
            prn=custom_callback,
            filter="ip and (tcp or udp)",
            timeout=duration,
            store=0
        )
    except Exception as e:
        print(f"Error during sniff: {e}")
        print("Tip: On Windows, you MUST run this script in an Administrator terminal!")
        return
        
    print(f"⏹️ CAPTURING FINISHED. Captured {len(packet_list)} packets.")
    
    if len(packet_list) == 0:
        print("No packets captured. Please check if your terminal is running as Administrator.")
        return
        
    df = pd.DataFrame(packet_list)
    
    # Append to existing csv if it exists, otherwise create new
    if os.path.exists(output_path):
        df_old = pd.read_csv(output_path)
        df_new = pd.concat([df_old, df], ignore_index=True)
        df_new.to_csv(output_path, index=False)
        print(f"Appended packets to {output_path}. Total raw packets in dataset: {len(df_new)}")
    else:
        df.to_csv(output_path, index=False)
        print(f"Saved new dataset to {output_path}. Total raw packets: {len(df)}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/capture_data.py <label> [duration_seconds]")
        print("Available labels: streaming, video_call, file_download, web_browsing, gaming, beaconing, idle")
        sys.exit(1)
        
    label = sys.argv[1]
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    
    valid_labels = ["streaming", "video_call", "file_download", "web_browsing", "gaming", "beaconing", "idle"]
    if label not in valid_labels:
        print(f"Invalid label. Choose from: {valid_labels}")
        sys.exit(1)
        
    capture_activity(label, duration)

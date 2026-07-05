import os
import numpy as np
import pandas as pd

def preprocess_packets(input_path=None, output_dir="data/processed", seq_len=50):
    if input_path is None:
        if os.path.exists("data/raw/real_packets.csv"):
            input_path = "data/raw/real_packets.csv"
        else:
            input_path = "data/raw/synthetic_packets.csv"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading packet dataset from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Group by flow_id
    grouped = df.groupby("flow_id")
    
    agg_features = []
    seq_features_list = []
    labels = []
    flow_ids = []
    
    print(f"Processing {len(grouped)} flows...")
    for flow_id, group in grouped:
        # Sort packets by timestamp
        group = group.sort_values("timestamp")
        
        # Core packet data
        timestamps = group["timestamp"].values
        sizes = group["size"].values
        directions = group["direction"].values
        label = group["label"].iloc[0]
        
        # Calculate Inter-Arrival Times (IAT)
        iats = np.diff(timestamps, prepend=timestamps[0])
        
        # 1. Extract Sequence Features (first N=50 packets)
        # Pad if flow has fewer packets than seq_len
        actual_len = len(sizes)
        
        seq_sizes = np.zeros(seq_len)
        seq_dirs = np.zeros(seq_len)
        seq_iats = np.zeros(seq_len)
        
        limit = min(actual_len, seq_len)
        seq_sizes[:limit] = sizes[:limit]
        seq_dirs[:limit] = directions[:limit]
        seq_iats[:limit] = iats[:limit]
        
        # Combined sequence feature: shape (seq_len, 3)
        flow_seq = np.stack([seq_sizes, seq_dirs, seq_iats], axis=-1)
        seq_features_list.append(flow_seq)
        
        # 2. Extract Aggregate Statistical Features
        total_packets = actual_len
        total_bytes = np.sum(sizes)
        duration = timestamps[-1] - timestamps[0]
        
        # Outbound vs Inbound breakdown
        out_mask = directions == 1
        in_mask = directions == -1
        
        out_bytes = np.sum(sizes[out_mask])
        in_bytes = np.sum(sizes[in_mask])
        
        mean_size = np.mean(sizes)
        std_size = np.std(sizes) if len(sizes) > 1 else 0.0
        
        mean_iat = np.mean(iats)
        std_iat = np.std(iats) if len(iats) > 1 else 0.0
        
        byte_rate = total_bytes / duration if duration > 0 else 0.0
        packet_rate = total_packets / duration if duration > 0 else 0.0
        ratio_bytes = out_bytes / in_bytes if in_bytes > 0 else (out_bytes if out_bytes > 0 else 1.0)
        
        agg_features.append({
            "flow_id": flow_id,
            "total_packets": total_packets,
            "total_bytes": total_bytes,
            "duration": duration,
            "mean_size": mean_size,
            "std_size": std_size,
            "mean_iat": mean_iat,
            "std_iat": std_iat,
            "byte_rate": byte_rate,
            "packet_rate": packet_rate,
            "ratio_bytes": ratio_bytes,
            "label": label
        })
        
        labels.append(label)
        flow_ids.append(flow_id)
        
    # Convert lists to final structures
    df_agg = pd.DataFrame(agg_features)
    df_labels = pd.DataFrame({"flow_id": flow_ids, "label": labels})
    seq_features_arr = np.array(seq_features_list) # shape: (num_flows, seq_len, 3)
    
    # Save files
    agg_out_path = os.path.join(output_dir, "flow_features_agg.csv")
    seq_out_path = os.path.join(output_dir, "flow_features_seq.npy")
    labels_out_path = os.path.join(output_dir, "flow_labels.csv")
    
    df_agg.to_csv(agg_out_path, index=False)
    np.save(seq_out_path, seq_features_arr)
    df_labels.to_csv(labels_out_path, index=False)
    
    print(f"Preprocess complete!")
    print(f"Saved aggregate stats to: {agg_out_path}")
    print(f"Saved sequence array to: {seq_out_path} (shape: {seq_features_arr.shape})")
    print(f"Saved labels to: {labels_out_path}")

if __name__ == "__main__":
    preprocess_packets()

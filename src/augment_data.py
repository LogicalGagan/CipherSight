import os
import numpy as np
import pandas as pd

def augment_dataset(data_dir="data/processed", multiplier=30):
    seq_path = os.path.join(data_dir, "flow_features_seq.npy")
    labels_path = os.path.join(data_dir, "flow_labels.csv")
    
    if not os.path.exists(seq_path) or not os.path.exists(labels_path):
        raise FileNotFoundError("Reconstructed flow data not found. Please run preprocess.py first.")
        
    X = np.load(seq_path) # Shape: (num_flows, 50, 3)
    df_labels = pd.read_csv(labels_path)
    y = df_labels["label"].values
    flow_ids = df_labels["flow_id"].values
    
    num_flows, seq_len, num_features = X.shape
    print(f"Original dataset shape: {X.shape} ({num_flows} flows)")
    print(f"Augmenting dataset by a factor of {multiplier}x (including VPN simulations)...")
    
    augmented_X = []
    augmented_y = []
    augmented_ids = []
    
    # Keep original data
    augmented_X.append(X)
    augmented_y.extend(y)
    augmented_ids.extend(flow_ids)
    
    # Generate augmented flows (half normal, half VPN-simulated)
    for i in range(num_flows):
        flow_seq = X[i] # Shape: (50, 3) -> [size, direction, iat]
        flow_label = y[i]
        flow_id = flow_ids[i]
        
        for m in range(multiplier):
            aug_seq = flow_seq.copy()
            is_vpn = (m >= multiplier // 2) # Simulate VPN for half of the augmented data
            
            # --- FEATURE 1: Timing / Inter-arrival Time (IAT) ---
            # Normal jitter: stretch/compress by +-15%
            jitter_scale = np.random.uniform(0.85, 1.15, size=seq_len)
            aug_seq[:, 2] = aug_seq[:, 2] * jitter_scale
            
            if is_vpn:
                # VPN routing delay: add a random routing latency (20ms - 80ms) to every IAT
                vpn_delay = np.random.uniform(0.02, 0.08, size=seq_len)
                # Only delay active packets (where IAT > 0)
                active_iat_mask = aug_seq[:, 2] > 0
                aug_seq[active_iat_mask, 2] += vpn_delay[active_iat_mask]
                
            # --- FEATURE 2: Packet Size ---
            if is_vpn:
                # VPN Encapsulation Overhead: Add 60 to 80 bytes for VPN headers (IP/UDP/WireGuard)
                vpn_overhead = np.random.randint(60, 80, size=seq_len)
                non_zero_mask = aug_seq[:, 0] > 0
                # Apply overhead and clip to typical MTU (1500 bytes)
                aug_seq[non_zero_mask, 0] = np.clip(aug_seq[non_zero_mask, 0] + vpn_overhead[non_zero_mask], 64, 1500)
            else:
                # Normal size noise: +-15 bytes
                size_noise = np.random.randint(-15, 15, size=seq_len)
                non_zero_mask = aug_seq[:, 0] > 0
                aug_seq[non_zero_mask, 0] = np.clip(aug_seq[non_zero_mask, 0] + size_noise[non_zero_mask], 64, 1500)
                
            # --- FEATURE 3: Packet Loss Simulation ---
            if np.random.random() < 0.7:
                num_drops = np.random.randint(1, 4)
                active_indices = np.where(aug_seq[:, 0] > 0)[0]
                if len(active_indices) > 5:
                    drop_indices = np.random.choice(active_indices, size=min(num_drops, len(active_indices)-2), replace=False)
                    aug_seq[drop_indices, 0] = 0 # zero size
                    aug_seq[drop_indices, 1] = 0 # zero direction
                    aug_seq[drop_indices, 2] = 0 # zero IAT
                    
            suffix = "vpn" if is_vpn else "norm"
            augmented_X.append(np.expand_dims(aug_seq, axis=0))
            augmented_y.append(flow_label)
            augmented_ids.append(f"{flow_id}_aug_{suffix}_{m}")
            
    # Concatenate all data
    augmented_X = np.concatenate(augmented_X, axis=0)
    
    # Save files
    out_seq_path = os.path.join(data_dir, "flow_features_seq_aug.npy")
    out_labels_path = os.path.join(data_dir, "flow_labels_aug.csv")
    
    np.save(out_seq_path, augmented_X)
    df_aug_labels = pd.DataFrame({"flow_id": augmented_ids, "label": augmented_y})
    df_aug_labels.to_csv(out_labels_path, index=False)
    
    print(f"Data augmentation complete!")
    print(f"New augmented dataset shape: {augmented_X.shape} ({len(augmented_y)} flows)")
    print(f"Saved augmented sequences to: {out_seq_path}")
    print(f"Saved augmented labels to: {out_labels_path}")

if __name__ == "__main__":
    augment_dataset()

import os
import time
import numpy as np
import pandas as pd
import torch
import joblib
from collections import defaultdict
from model import CipherSightCNN

class LiveInferenceEngine:
    def __init__(self, model_dir="models", seq_len=50):
        self.seq_len = seq_len
        self.model_dir = model_dir
        
        # Load label encoder
        le_path = os.path.join(model_dir, "label_encoder.joblib")
        if not os.path.exists(le_path):
            raise FileNotFoundError(f"Label encoder not found at {le_path}. Please run train_dl.py first.")
        self.le = joblib.load(le_path)
        self.classes = self.le.classes_
        
        # Load PyTorch DL model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_cnn = CipherSightCNN(num_classes=len(self.classes))
        model_weights_path = os.path.join(model_dir, "ciphersight_cnn.pth")
        if os.path.exists(model_weights_path):
            self.model_cnn.load_state_dict(torch.load(model_weights_path, map_location=self.device))
            self.model_cnn.to(self.device)
            self.model_cnn.eval()
            self.has_cnn = True
        else:
            self.has_cnn = False
            
        # Load Local Random Forest model
        rf_path = os.path.join(model_dir, "baseline_rf.joblib")
        if os.path.exists(rf_path):
            self.model_rf = joblib.load(rf_path)
            self.has_rf = True
        else:
            self.has_rf = False
            
        # Load Public Benchmark Random Forest model (VPN-Ready)
        rf_public_path = os.path.join(model_dir, "baseline_rf_public.joblib")
        if os.path.exists(rf_public_path):
            self.model_rf_public = joblib.load(rf_public_path)
            self.has_rf_public = True
        else:
            self.has_rf_public = False
            
        # Active model type: 'rf_public', 'rf', or 'cnn'
        if self.has_rf_public:
            self.active_model_type = 'rf_public'
        elif self.has_rf:
            self.active_model_type = 'rf'
        else:
            self.active_model_type = 'cnn'
        
        # Flow database
        self.flows = defaultdict(list)
        self.flow_predictions = {}
        
    def set_model_type(self, model_type):
        if model_type == self.active_model_type:
            return
        if model_type == 'cnn' and not self.has_cnn:
            return
        if model_type == 'rf' and not self.has_rf:
            return
        if model_type == 'rf_public' and not self.has_rf_public:
            return
        self.active_model_type = model_type
        self.flow_predictions.clear()
        
    def process_packet(self, pkt_info):
        flow_id = pkt_info["flow_id"]
        self.flows[flow_id].append((
            pkt_info["timestamp"],
            pkt_info["size"],
            pkt_info["direction"]
        ))
        
        if len(self.flows[flow_id]) > self.seq_len * 2:
            self.flows[flow_id] = self.flows[flow_id][-self.seq_len:]
            
        if len(self.flows[flow_id]) >= 5:
            pred_class, confidence = self.predict_flow(flow_id)
            self.flow_predictions[flow_id] = {
                "prediction": pred_class,
                "confidence": confidence,
                "packet_count": len(self.flows[flow_id]),
                "total_bytes": sum(p[1] for p in self.flows[flow_id]),
                "last_seen": pkt_info["timestamp"],
                "protocol": pkt_info["protocol"]
            }
            
    def predict_flow(self, flow_id):
        packets = self.flows[flow_id]
        packets = sorted(packets, key=lambda x: x[0])
        
        timestamps = np.array([p[0] for p in packets])
        sizes = np.array([p[1] for p in packets])
        directions = np.array([p[2] for p in packets])
        
        iats = np.diff(timestamps, prepend=timestamps[0])
        
        # --- MODEL 1: Public Benchmark RF (VPN-Ready) ---
        if self.active_model_type == 'rf_public':
            duration = float(timestamps[-1] - timestamps[0])
            duration_ms = duration * 1000.0 # public model features are in milliseconds
            
            # Forward and Backward IATs
            f_times = timestamps[directions == 1]
            b_times = timestamps[directions == -1]
            
            f_iats = np.diff(f_times) * 1000.0 if len(f_times) > 1 else np.array([0.0])
            b_iats = np.diff(b_times) * 1000.0 if len(b_times) > 1 else np.array([0.0])
            
            total_fiat = float(np.sum(f_iats))
            total_biat = float(np.sum(b_iats))
            
            min_fiat = float(np.min(f_iats))
            min_biat = float(np.min(b_iats))
            max_fiat = float(np.max(f_iats))
            max_biat = float(np.max(b_iats))
            mean_fiat = float(np.mean(f_iats))
            mean_biat = float(np.mean(b_iats))
            
            flow_iats_ms = iats[1:] * 1000.0 if len(iats) > 1 else np.array([0.0])
            min_flowiat = float(np.min(flow_iats_ms))
            max_flowiat = float(np.max(flow_iats_ms))
            mean_flowiat = float(np.mean(flow_iats_ms))
            std_flowiat = float(np.std(flow_iats_ms)) if len(flow_iats_ms) > 1 else 0.0
            
            flowPktsPerSecond = len(sizes) / duration if duration > 0 else 0.0
            flowBytesPerSecond = np.sum(sizes) / duration if duration > 0 else 0.0
            
            feat_df = pd.DataFrame([{
                "duration": duration_ms,
                "total_fiat": total_fiat,
                "total_biat": total_biat,
                "min_fiat": min_fiat,
                "min_biat": min_biat,
                "max_fiat": max_fiat,
                "max_biat": max_biat,
                "mean_fiat": mean_fiat,
                "mean_biat": mean_biat,
                "flowPktsPerSecond": flowPktsPerSecond,
                "flowBytesPerSecond": flowBytesPerSecond,
                "min_flowiat": min_flowiat,
                "max_flowiat": max_flowiat,
                "mean_flowiat": mean_flowiat,
                "std_flowiat": std_flowiat
            }])
            
            pred_class = self.model_rf_public.predict(feat_df)[0]
            probs = self.model_rf_public.predict_proba(feat_df)[0]
            pred_idx = list(self.model_rf_public.classes_).index(pred_class)
            confidence = probs[pred_idx]
            return pred_class.lower(), float(confidence)
            
        # --- MODEL 2: Local Random Forest ---
        elif self.active_model_type == 'rf':
            total_packets = len(sizes)
            total_bytes = int(np.sum(sizes))
            duration = float(timestamps[-1] - timestamps[0])
            mean_size = float(np.mean(sizes))
            std_size = float(np.std(sizes)) if len(sizes) > 1 else 0.0
            mean_iat = float(np.mean(iats))
            std_iat = float(np.std(iats)) if len(iats) > 1 else 0.0
            byte_rate = total_bytes / duration if duration > 0 else 0.0
            packet_rate = total_packets / duration if duration > 0 else 0.0
            
            out_bytes = np.sum(sizes[directions == 1])
            in_bytes = np.sum(sizes[directions == -1])
            ratio_bytes = float(out_bytes / in_bytes if in_bytes > 0 else 1.0)
            
            feat_df = pd.DataFrame([{
                "total_packets": total_packets,
                "total_bytes": total_bytes,
                "duration": duration,
                "mean_size": mean_size,
                "std_size": std_size,
                "mean_iat": mean_iat,
                "std_iat": std_iat,
                "byte_rate": byte_rate,
                "packet_rate": packet_rate,
                "ratio_bytes": ratio_bytes
            }])
            
            pred_class = self.model_rf.predict(feat_df)[0]
            probs = self.model_rf.predict_proba(feat_df)[0]
            pred_idx = list(self.model_rf.classes_).index(pred_class)
            confidence = probs[pred_idx]
            return pred_class, float(confidence)
            
        # --- MODEL 3: PyTorch 1D-CNN (Sequence-based) ---
        else:
            actual_len = len(sizes)
            seq_sizes = np.zeros(self.seq_len)
            seq_dirs = np.zeros(self.seq_len)
            seq_iats = np.zeros(self.seq_len)
            
            limit = min(actual_len, self.seq_len)
            seq_sizes[:limit] = sizes[-limit:]
            seq_dirs[:limit] = directions[-limit:]
            seq_iats[:limit] = iats[-limit:]
            
            seq_sizes = seq_sizes / 1500.0
            seq_iats = np.log1p(seq_iats)
            
            seq = np.stack([seq_sizes, seq_dirs, seq_iats], axis=-1)
            input_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model_cnn(input_tensor)
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                
            pred_idx = np.argmax(probabilities)
            pred_class = self.classes[pred_idx]
            confidence = probabilities[pred_idx]
            return pred_class, float(confidence)
        
    def get_predictions_df(self):
        if not self.flow_predictions:
            return pd.DataFrame()
            
        data = []
        for flow_id, info in list(self.flow_predictions.items()):
            try:
                parts = flow_id.split("_")
                proto = parts[1]
                conn = parts[0].split("->")
                src = conn[0]
                dst = conn[1]
            except Exception:
                src, dst, proto = "Unknown", "Unknown", info["protocol"]
                
            data.append({
                "Flow ID": flow_id,
                "Source": src,
                "Destination": dst,
                "Protocol": proto,
                "Packets": info["packet_count"],
                "Volume (Bytes)": info["total_bytes"],
                "Last Seen": time.strftime('%H:%M:%S', time.localtime(info["last_seen"])),
                "Predicted Application": info["prediction"],
                "Confidence": f"{info['confidence'] * 100:.1f}%"
            })
            
        return pd.DataFrame(data)

if __name__ == "__main__":
    engine = LiveInferenceEngine()
    print("Inference Engine ready.")

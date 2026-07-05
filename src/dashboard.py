import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import threading
import time
import random
from scapy.all import sniff
from capture import packet_callback, list_interfaces
from inference import LiveInferenceEngine

# Set page configuration for sleek look
st.set_page_config(
    page_title="CipherSight — Traffic Silhouette Classifier",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styles for premium dark theme look
st.markdown("""
<style>
    .main {
        background-color: #0f111a;
        color: #ffffff;
    }
    .stMetric {
        background-color: #1a1c24;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #2d3142;
    }
    div[data-testid="metric-container"] {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "engine" not in st.session_state or not hasattr(st.session_state.engine, "set_model_type"):
    st.session_state.engine = LiveInferenceEngine()
if "capturing" not in st.session_state:
    st.session_state.capturing = False
if "packet_list" not in st.session_state:
    st.session_state.packet_list = []
if "demo_mode" not in st.session_state:
    st.session_state.demo_mode = False
if "stop_event" not in st.session_state:
    st.session_state.stop_event = threading.Event()

# Background thread function for live capturing
def background_capture(engine, stop_event, interface, filter_str="ip and (tcp or udp)"):
    def prn(pkt):
        if stop_event.is_set():
            raise SystemExit()
        
        pkt_data = []
        packet_callback(pkt, pkt_data)
        if pkt_data:
            engine.process_packet(pkt_data[0])

    try:
        sniff(iface=interface, prn=prn, filter=filter_str, store=0, stop_filter=lambda x: stop_event.is_set())
    except Exception as e:
        print(f"Sniffer stopped: {e}")

# Background thread function for demo simulation
def background_demo(engine, stop_event):
    labels = ["streaming", "video_call", "file_download", "web_browsing", "gaming", "beaconing", "idle"]
    client_ip = "192.168.1.100"
    
    # Generate some ongoing fake flows
    active_flows = []
    for i in range(10):
        srv_ip = f"10.0.0.{10 + i}"
        label = random.choice(labels)
        proto = "TCP" if label in ["streaming", "file_download", "web_browsing", "beaconing"] else "UDP"
        flow_key = f"{client_ip}:{random.randint(49152, 65535)}->{srv_ip}:{443 if label != 'gaming' else 30000}_{proto}"
        active_flows.append((flow_key, label, proto, srv_ip))

    while not stop_event.is_set():
        flow_key, label, proto, srv_ip = random.choice(active_flows)
        
        # Decide direction & size based on label profile
        direction = 1 if random.random() < 0.5 else -1
        if label == "streaming":
            size = random.randint(1300, 1450) if direction == -1 else random.randint(64, 200)
        elif label == "video_call":
            size = random.randint(200, 600)
        elif label == "file_download":
            size = random.randint(1400, 1460) if direction == -1 else 64
        elif label == "gaming":
            size = random.randint(60, 180)
        elif label == "beaconing":
            size = random.randint(80, 150)
        else: # web or idle
            size = random.choice([64, 512, 1400])
            
        pkt = {
            "timestamp": time.time(),
            "src_ip": client_ip if direction == 1 else srv_ip,
            "dst_ip": srv_ip if direction == 1 else client_ip,
            "src_port": int(flow_key.split(":")[1].split("->")[0]) if direction == 1 else (443 if label != 'gaming' else 30000),
            "dst_port": (443 if label != 'gaming' else 30000) if direction == 1 else int(flow_key.split(":")[1].split("->")[0]),
            "protocol": proto,
            "size": size,
            "direction": direction,
            "flow_id": flow_key
        }
        
        engine.process_packet(pkt)
        time.sleep(random.uniform(0.05, 0.2))

# --- UI HEADER ---
st.title("👁️ CipherSight")
st.subheader("Encrypted Network Traffic Silhouette Classifier")
st.write("Identify application profiles from encrypted metadata (packet sizes, timing, direction) — *no payload decryption required.*")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Capture Configuration")

demo_mode = st.sidebar.checkbox("Demo / Simulation Mode", value=False, help="Simulate ongoing flow traffic for evaluation without needing administrator privileges.")
st.session_state.demo_mode = demo_mode

interfaces = list_interfaces()
selected_iface = st.sidebar.selectbox("Network Interface", options=interfaces, disabled=demo_mode)

st.sidebar.markdown("---")
st.sidebar.header("Model Selection")
model_choice = st.sidebar.selectbox(
    "Active ML Classifier",
    options=["Public Random Forest (VPN-Ready)", "1D-CNN (Deep Learning)", "Local Random Forest"],
    index=0
)
if "Public" in model_choice:
    model_type = 'rf_public'
elif "1D-CNN" in model_choice:
    model_type = 'cnn'
else:
    model_type = 'rf'
st.session_state.engine.set_model_type(model_type)

st.sidebar.markdown("---")
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("▶️ Start Capture", use_container_width=True, disabled=st.session_state.capturing):
        st.session_state.capturing = True
        st.session_state.stop_event.clear()
        
        if demo_mode:
            t = threading.Thread(
                target=background_demo, 
                args=(st.session_state.engine, st.session_state.stop_event), 
                daemon=True
            )
            t.start()
        else:
            t = threading.Thread(
                target=background_capture, 
                args=(st.session_state.engine, st.session_state.stop_event, selected_iface), 
                daemon=True
            )
            t.start()
        st.rerun()

with col2:
    if st.button("⏹️ Stop Capture", use_container_width=True, disabled=not st.session_state.capturing):
        st.session_state.capturing = False
        st.session_state.stop_event.set()
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("""
### Model Profiles
* **Public Random Forest (VPN-Ready)**: Trained on 60,000 benchmark flows. Can classify web browsing, streaming, file downloads, VOIP (calls) even when encapsulated in a VPN tunnel!
* **1D-CNN Sequence**: Analyzes the raw sequence of packet sizes/timings. Trained on your local augmented Wi-Fi traffic (90.99% accuracy).
* **Local Random Forest**: Simple baseline trained on local traffic statistics.
""")

# --- MAIN DASHBOARD AREA ---
df_predictions = st.session_state.engine.get_predictions_df()

# Metrics Row
col_m1, col_m2, col_m3, col_m4 = st.columns(4)

active_flow_count = len(df_predictions) if not df_predictions.empty else 0
total_pkts = df_predictions["Packets"].astype(int).sum() if not df_predictions.empty else 0
total_bytes = df_predictions["Volume (Bytes)"].astype(int).sum() if not df_predictions.empty else 0

with col_m1:
    st.metric("Active Flows Tracked", active_flow_count)
with col_m2:
    st.metric("Total Packets Sniffed", f"{total_pkts:,}")
with col_m3:
    st.metric("Total Network Volume", f"{total_bytes / (1024*1024):.2f} MB")
with col_m4:
    status_label = "🟢 Sniffing Active" if st.session_state.capturing else "⚪ Idle"
    if demo_mode and st.session_state.capturing:
        status_label = "⚡ Simulation Active"
    st.metric("System Status", status_label)

st.markdown("### Real-time Traffic Analysis")

# Two column layout for charts and table
col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("#### Traffic Mixture")
    if not df_predictions.empty:
        mix = df_predictions.groupby("Predicted Application")["Volume (Bytes)"].sum().reset_index()
        fig = px.pie(
            mix, 
            values="Volume (Bytes)", 
            names="Predicted Application",
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.Tealgrn
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            margin=dict(t=10, b=10, l=10, r=10),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No active flows captured yet. Click 'Start Capture' to begin.")

with col_right:
    st.markdown("#### Flow Distribution")
    if not df_predictions.empty:
        flow_mix = df_predictions["Predicted Application"].value_counts().reset_index()
        flow_mix.columns = ["Application", "Active Connections"]
        fig2 = px.bar(
            flow_mix,
            x="Application",
            y="Active Connections",
            color="Application",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            margin=dict(t=10, b=10, l=10, r=10),
            height=300,
            showlegend=False
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Start capture to view active flow distributions.")

# Live flow table below
st.markdown("---")
st.markdown("### Live Classified Connections (Updated dynamically)")

if not df_predictions.empty:
    st.dataframe(
        df_predictions.sort_values(by="Packets", ascending=False),
        use_container_width=True,
        hide_index=True
    )
else:
    st.markdown("*No active connections recorded in session.*")

# Autorefresh to update dashboard dynamically
if st.session_state.capturing:
    time.sleep(1.0)
    st.rerun()

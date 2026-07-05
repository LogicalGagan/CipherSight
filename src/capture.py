import sys
import os
import time
from scapy.all import sniff, IP, TCP, UDP, get_if_list

def list_interfaces():
    """Lists available network interfaces."""
    print("Available Network Interfaces:")
    interfaces = get_if_list()
    for idx, iface in enumerate(interfaces):
        print(f"[{idx}] {iface}")
    return interfaces

def packet_callback(packet, packet_list):
    """
    Callback function to process each sniffed packet.
    Extracts key metadata: timestamp, size, src/dst ip, src/dst port, protocol, direction
    """
    if IP in packet:
        ip_layer = packet[IP]
        proto = "TCP" if TCP in packet else ("UDP" if UDP in packet else "OTHER")
        
        if proto == "OTHER":
            return
            
        sport = packet[TCP].sport if TCP in packet else packet[UDP].sport
        dport = packet[TCP].dport if TCP in packet else packet[UDP].dport
        
        # Simple heuristic for direction (local IP vs external IP)
        # Assuming typical home subnets: 192.168.x.x, 10.x.x.x, 172.16.x.x
        # If src_ip is local, it's outbound (+1). Otherwise, inbound (-1).
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        
        is_local_src = (
            src_ip.startswith("192.168.") or 
            src_ip.startswith("10.") or 
            src_ip.startswith("172.") or
            src_ip == "127.0.0.1"
        )
        direction = 1 if is_local_src else -1
        
        # Size of the IP packet
        size = len(packet)
        timestamp = packet.time
        
        # Unique flow ID (5-tuple: src_ip, dst_ip, sport, dport, proto)
        # To match bidirectional flows, we sort the ip:port pairs so they map to the same ID
        if src_ip < dst_ip:
            flow_id = f"{src_ip}:{sport}->{dst_ip}:{dport}_{proto}"
        else:
            flow_id = f"{dst_ip}:{dport}->{src_ip}:{sport}_{proto}"
            
        packet_info = {
            "timestamp": float(timestamp),
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": sport,
            "dst_port": dport,
            "protocol": proto,
            "size": size,
            "direction": direction,
            "flow_id": flow_id
        }
        packet_list.append(packet_info)

def capture_live(interface, duration=30, filter_str="ip and (tcp or udp)"):
    """
    Sniffs live traffic on a given interface for a specified duration (seconds).
    Returns a list of captured packet metadata.
    """
    print(f"Starting capture on interface: {interface} for {duration} seconds...")
    packet_list = []
    
    # Run scapy sniff
    sniff(
        iface=interface,
        prn=lambda pkt: packet_callback(pkt, packet_list),
        filter=filter_str,
        timeout=duration,
        store=0
    )
    
    print(f"Capture completed. Sniffed {len(packet_list)} packets.")
    return packet_list

if __name__ == "__main__":
    interfaces = list_interfaces()
    if len(interfaces) > 0:
        print("\nTo test capture, run with: python src/capture.py <interface_name_or_index> <duration>")
        if len(sys.argv) > 1:
            idx_or_name = sys.argv[1]
            duration = int(sys.argv[2]) if len(sys.argv) > 2 else 10
            
            # Resolve index or name
            if idx_or_name.isdigit():
                iface = interfaces[int(idx_or_name)]
            else:
                iface = idx_or_name
                
            pkts = capture_live(iface, duration=duration)
            if pkts:
                import pandas as pd
                df = pd.DataFrame(pkts)
                print(df.head())

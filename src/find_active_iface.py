import time
from scapy.all import sniff, get_if_list, IP

def test_interface(iface, duration=2):
    pkt_count = 0
    def count_pkt(pkt):
        nonlocal pkt_count
        if IP in pkt:
            pkt_count += 1

    try:
        # Sniff briefly
        sniff(iface=iface, prn=count_pkt, timeout=duration)
        return pkt_count
    except Exception as e:
        # Return -1 if interface can't be sniffed (needs admin or unavailable)
        return -1

def main():
    print("Scanning network interfaces for activity...")
    print("Please make sure you are playing a YouTube video or browsing a website right now so we detect traffic!")
    print("-" * 60)
    
    interfaces = get_if_list()
    active_interfaces = []
    
    for idx, iface in enumerate(interfaces):
        print(f"Testing interface [{idx}]: {iface[:60]}... ", end="", flush=True)
        count = test_interface(iface)
        if count > 0:
            print(f"ACTIVE ({count} packets detected)")
            active_interfaces.append((idx, iface, count))
        elif count == 0:
            print("Idle (No traffic)")
        else:
            print("Failed to open (Permission or disconnected)")
            
    print("-" * 60)
    if active_interfaces:
        print("Active interfaces detected:")
        for idx, iface, count in active_interfaces:
            print(f" -> Index [{idx}] with {count} packets: {iface}")
    else:
        print("No active interfaces found. Try running this command in an Administrator terminal!")

if __name__ == "__main__":
    main()

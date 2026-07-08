import requests
import json

# Replace 'YOUR_MAC_IP' with your Mac's actual local IP address (e.g., 192.168.1.50)
# Find it by running 'ipconfig getifaddr en0' on your Mac terminal.
API_URL = "http://192.168.31.182:8000/api/v1/analyze"

# The test data your friend wants to check
test_payload = {
    "data": {
        "device": "eth0",
        "instance": "172.20.20.3:9100",
        "bandwidth_bps": 16.2,
        "latency_ms": 17.6,
        "jitter_ms": 2.1,
        "packet_loss_percent": 0.0,
        "bgp_status": 1
    }
}

print(f"Sending data to {API_URL}...")

try:
    response = requests.post(API_URL, json=test_payload)
    response.raise_for_status() # Check for HTTP errors
    
    # Print the API output
    result = response.json()
    print("\n--- API RESPONSE ---")
    print(f"Collision Detected: {result['collision_detected']}")
    print(f"Similarity Score:   {result['max_similarity_score']}")
    print(f"Llama 3 Analysis:\n{result['analysis']}")
    
except Exception as e:
    print(f"Error connecting to API: {e}")
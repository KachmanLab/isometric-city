"""
Quick test script to verify the agent server is working.

Usage:
    uv run python gym/test_agent_server.py
"""

import requests
import numpy as np

SERVER_URL = "http://127.0.0.1:5001"


def test_health():
    """Test the health endpoint."""
    print("Testing /health endpoint...")
    try:
        response = requests.get(f"{SERVER_URL}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_info():
    """Test the info endpoint."""
    print("\nTesting /info endpoint...")
    try:
        response = requests.get(f"{SERVER_URL}/info")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_predict():
    """Test the predict endpoint."""
    print("\nTesting /predict endpoint...")

    # Create a simple test observation
    grid_size = 16
    grid = np.zeros((grid_size, grid_size), dtype=int).tolist()

    payload = {
        "grid": grid,
        "population": 100,
        "budget": 50000.0
    }

    try:
        response = requests.post(
            f"{SERVER_URL}/predict",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status: {response.status_code}")
        data = response.json()
        print(f"Response: {data}")

        if response.status_code == 200:
            action_details = data.get('action_details', {})
            print(f"\nAgent action:")
            print(f"  x: {action_details.get('x')}")
            print(f"  y: {action_details.get('y')}")
            print(f"  building_type: {action_details.get('building_type')}")
            return True
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


def main():
    print("Agent Server Test")
    print("=" * 50)

    # Test all endpoints
    health_ok = test_health()
    info_ok = test_info()
    predict_ok = test_predict()

    print("\n" + "=" * 50)
    print("Results:")
    print(f"  Health endpoint: {'OK' if health_ok else 'FAILED'}")
    print(f"  Info endpoint: {'OK' if info_ok else 'FAILED'}")
    print(f"  Predict endpoint: {'OK' if predict_ok else 'FAILED'}")

    if health_ok and info_ok and predict_ok:
        print("\nAll tests passed! Agent server is working correctly.")
        return 0
    else:
        print("\nSome tests failed. Check the agent server.")
        return 1


if __name__ == '__main__':
    exit(main())

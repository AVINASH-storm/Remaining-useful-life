#!/usr/bin/env python3
"""Test the backend API endpoint directly to reproduce the error"""

import requests
import json

def test_api_endpoint():
    """Test the API endpoint that's failing"""
    
    # API base URL (assuming running on localhost:8000)
    base_url = "http://localhost:8000"
    
    # Test endpoint to see what models are available
    try:
        print("Testing /api/v1/models endpoint...")
        response = requests.get(f"{base_url}/api/v1/models")
        if response.status_code == 200:
            models = response.json()
            print(f"Available models: {json.dumps(models, indent=2)}")
        else:
            print(f"Models endpoint failed: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Failed to connect to API: {e}")
        return
    
    # Test a prediction request that should reproduce the error
    prediction_request = {
        "subset": "FD001",
        "model_type": "ensemble",
        "engine_data": [
            {
                "unit_id": 1,
                "time_cycle": 1,
                "operational_settings": {
                    "setting_1": 20.0,
                    "setting_2": 0.6,
                    "setting_3": 100.0
                },
                "sensor_data": [
                    {"sensor_id": 2, "value": 517.0},
                    {"sensor_id": 3, "value": 595.0},
                    {"sensor_id": 4, "value": 1403.0}
                ]
            }
        ]
    }
    
    try:
        print("\nTesting /api/v1/predict endpoint...")
        response = requests.post(
            f"{base_url}/api/v1/predict",
            json=prediction_request,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"Status code: {response.status_code}")
        print(f"Response: {response.text}")
        
        if response.status_code == 200:
            result = response.json()
            print("Prediction successful!")
        else:
            print("Prediction failed - this should reproduce the error")
            
    except Exception as e:
        print(f"Failed to make prediction request: {e}")

if __name__ == "__main__":
    test_api_endpoint()
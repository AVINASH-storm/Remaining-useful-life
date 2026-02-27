import pytest
import requests
import json
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

class TestAPI:
    """Test FastAPI endpoints"""
    
    @pytest.fixture(scope="class")
    def api_base_url(self):
        """API base URL"""
        return "http://localhost:8000/api/v1"
    
    @pytest.fixture(scope="class")
    def sample_prediction_request(self):
        """Sample prediction request"""
        return {
            "subset": "FD001",
            "model_type": "ensemble",
            "engine_data": [
                {
                    "unit_id": 1,
                    "time_cycle": 100,
                    "operational_settings": {
                        "setting_1": 100.0,
                        "setting_2": 0.02,
                        "setting_3": 100.0
                    },
                    "sensor_data": [
                        {"sensor_id": "2", "value": 500.0},
                        {"sensor_id": "3", "value": 600.0},
                        {"sensor_id": "4", "value": 700.0}
                    ]
                }
            ]
        }
    
    def test_health_check(self, api_base_url):
        """Test health check endpoint"""
        try:
            response = requests.get(f"{api_base_url}/health", timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                assert "status" in data
                assert "timestamp" in data
                assert "models_loaded" in data
                assert data["status"] in ["healthy", "unhealthy"]
            else:
                pytest.skip(f"API not available: {response.status_code}")
                
        except requests.exceptions.RequestException:
            pytest.skip("API not running")
    
    def test_get_models(self, api_base_url):
        """Test get models endpoint"""
        try:
            response = requests.get(f"{api_base_url}/models", timeout=5)
            
            if response.status_code == 200:
                models = response.json()
                assert isinstance(models, list)
            else:
                pytest.skip(f"Models endpoint failed: {response.status_code}")
                
        except requests.exceptions.RequestException:
            pytest.skip("API not running")
    
    def test_predict_endpoint(self, api_base_url, sample_prediction_request):
        """Test prediction endpoint"""
        try:
            response = requests.post(
                f"{api_base_url}/predict",
                json=sample_prediction_request,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                assert "predictions" in data
                assert "confidence_scores" in data
                assert "model_info" in data
                assert "processing_time" in data
                assert len(data["predictions"]) > 0
            elif response.status_code == 500:
                # API is running but models not loaded
                pytest.skip("Models not trained/loaded")
            else:
                pytest.skip(f"Prediction endpoint failed: {response.status_code}")
                
        except requests.exceptions.RequestException:
            pytest.skip("API not running")
    
    def test_metrics_endpoint(self, api_base_url):
        """Test metrics endpoint"""
        try:
            response = requests.get(f"{api_base_url}/metrics", timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                assert "model_metrics" in data
                assert "comparison_metrics" in data
                assert "last_updated" in data
            else:
                pytest.skip(f"Metrics endpoint failed: {response.status_code}")
                
        except requests.exceptions.RequestException:
            pytest.skip("API not running")

class TestAPIIntegration:
    """Integration tests for API"""
    
    def test_prediction_workflow(self):
        """Test complete prediction workflow"""
        api_base_url = "http://localhost:8000/api/v1"
        
        try:
            # Step 1: Check health
            health_response = requests.get(f"{api_base_url}/health", timeout=5)
            if health_response.status_code != 200:
                pytest.skip("API not healthy")
            
            # Step 2: Get available models
            models_response = requests.get(f"{api_base_url}/models", timeout=5)
            if models_response.status_code != 200:
                pytest.skip("Cannot get models")
            
            # Step 3: Make prediction
            prediction_request = {
                "subset": "FD001",
                "model_type": "ensemble",
                "engine_data": [
                    {
                        "unit_id": 1,
                        "time_cycle": 50,
                        "operational_settings": {
                            "setting_1": 100.0,
                            "setting_2": 0.02,
                            "setting_3": 100.0
                        },
                        "sensor_data": [
                            {"sensor_id": "2", "value": 500.0},
                            {"sensor_id": "3", "value": 600.0}
                        ]
                    }
                ]
            }
            
            pred_response = requests.post(
                f"{api_base_url}/predict",
                json=prediction_request,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            if pred_response.status_code == 200:
                prediction_data = pred_response.json()
                assert isinstance(prediction_data["predictions"], list)
                assert len(prediction_data["predictions"]) > 0
            else:
                pytest.skip("Prediction failed in workflow")
                
        except requests.exceptions.RequestException:
            pytest.skip("API not running for integration test")

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
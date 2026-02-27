#!/usr/bin/env python3
"""
API Testing Script for RULEnsemble Predict Error Fix
Tests the backend API endpoints with various scenarios
"""

import requests
import json
import time
import sys
from typing import Dict, Any

class APITester:
    """Test the backend API endpoints"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self.test_results = {}
    
    def log_test(self, test_name: str, passed: bool, message: str = "", response_data: Any = None):
        """Log test result"""
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {test_name}")
        if message:
            print(f"    {message}")
        if response_data:
            print(f"    Response: {json.dumps(response_data, indent=6)}")
        
        self.test_results[test_name] = {
            "passed": passed,
            "message": message,
            "response": response_data
        }
    
    def test_health_endpoint(self):
        """Test the health endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/api/v1/health")
            
            if response.status_code == 200:
                data = response.json()
                self.log_test("Health Endpoint", True, 
                            f"Status: {data.get('status')}, Models: {len(data.get('models_loaded', []))}", 
                            data)
                return True
            else:
                self.log_test("Health Endpoint", False, 
                            f"Status code: {response.status_code}", 
                            response.text)
                return False
        except Exception as e:
            self.log_test("Health Endpoint", False, str(e))
            return False
    
    def test_models_endpoint(self):
        """Test the models endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/api/v1/models")
            
            if response.status_code == 200:
                data = response.json()
                ensemble_models = [m for m in data if m.get('type') == 'ensemble']
                self.log_test("Models Endpoint", True, 
                            f"Total models: {len(data)}, Ensemble models: {len(ensemble_models)}", 
                            data)
                return True
            else:
                self.log_test("Models Endpoint", False, 
                            f"Status code: {response.status_code}", 
                            response.text)
                return False
        except Exception as e:
            self.log_test("Models Endpoint", False, str(e))
            return False
    
    def test_ensemble_prediction(self):
        """Test ensemble prediction with valid data"""
        try:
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
                            {"sensor_id": "2", "value": 517.0},
                            {"sensor_id": "3", "value": 595.0},
                            {"sensor_id": "4", "value": 1403.0},
                            {"sensor_id": "7", "value": 554.0},
                            {"sensor_id": "8", "value": 1368.0},
                            {"sensor_id": "9", "value": 4655.0},
                            {"sensor_id": "11", "value": 47.0},
                            {"sensor_id": "12", "value": 521.66},
                            {"sensor_id": "13", "value": 2388.02},
                            {"sensor_id": "14", "value": 8142.0},
                            {"sensor_id": "15", "value": 8.4},
                            {"sensor_id": "17", "value": 392.0},
                            {"sensor_id": "20", "value": 30.4},
                            {"sensor_id": "21", "value": 46.0}
                        ]
                    }
                ]
            }
            
            start_time = time.time()
            response = self.session.post(f"{self.base_url}/api/v1/predict", json=prediction_request)
            duration = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                predictions = data.get('predictions', [])
                has_predictions = len(predictions) > 0
                processing_time = data.get('processing_time', 0)
                
                if has_predictions:
                    self.log_test("Ensemble Prediction", True, 
                                f"Predictions: {len(predictions)}, Processing time: {processing_time:.3f}s", 
                                data)
                    return True
                else:
                    self.log_test("Ensemble Prediction", False, "No predictions returned", data)
                    return False
            else:
                self.log_test("Ensemble Prediction", False, 
                            f"Status code: {response.status_code}, Time: {duration:.3f}s", 
                            response.text)
                return False
        except Exception as e:
            self.log_test("Ensemble Prediction", False, str(e))
            return False
    
    def test_ensemble_load_endpoint(self):
        """Test the model load endpoint for ensemble"""
        try:
            response = self.session.post(f"{self.base_url}/api/v1/models/FD001/ensemble/load")
            
            if response.status_code == 200:
                data = response.json()
                status = data.get('status', '')
                model_info = data.get('model_info', {})
                
                if status == 'success':
                    self.log_test("Ensemble Load Endpoint", True, 
                                f"Model loaded successfully", 
                                data)
                    return True
                else:
                    self.log_test("Ensemble Load Endpoint", False, 
                                f"Load failed: {status}", 
                                data)
                    return False
            else:
                self.log_test("Ensemble Load Endpoint", False, 
                            f"Status code: {response.status_code}", 
                            response.text)
                return False
        except Exception as e:
            self.log_test("Ensemble Load Endpoint", False, str(e))
            return False
    
    def test_ensemble_metrics_endpoint(self):
        """Test the model metrics endpoint for ensemble"""
        try:
            response = self.session.get(f"{self.base_url}/api/v1/models/FD001/ensemble/metrics")
            
            if response.status_code == 200:
                data = response.json()
                has_rmse = 'rmse' in data
                rmse_value = data.get('rmse', 'N/A')
                
                self.log_test("Ensemble Metrics Endpoint", True, 
                            f"RMSE: {rmse_value}", 
                            data)
                return True
            else:
                self.log_test("Ensemble Metrics Endpoint", False, 
                            f"Status code: {response.status_code}", 
                            response.text)
                return False
        except Exception as e:
            self.log_test("Ensemble Metrics Endpoint", False, str(e))
            return False
    
    def test_error_handling(self):
        """Test API error handling with invalid requests"""
        try:
            # Test with invalid subset
            invalid_request = {
                "subset": "INVALID",
                "model_type": "ensemble",
                "engine_data": []
            }
            
            response = self.session.post(f"{self.base_url}/api/v1/predict", json=invalid_request)
            
            if response.status_code == 400:
                self.log_test("Error Handling - Invalid Subset", True, 
                            "Correctly returned 400 for invalid subset", 
                            response.text)
                return True
            else:
                self.log_test("Error Handling - Invalid Subset", False, 
                            f"Expected 400, got {response.status_code}", 
                            response.text)
                return False
        except Exception as e:
            self.log_test("Error Handling - Invalid Subset", False, str(e))
            return False
    
    def run_all_tests(self):
        """Run all API tests"""
        print("=" * 60)
        print("API TESTING FOR ENSEMBLE PREDICT ERROR FIX")
        print("=" * 60)
        print(f"Base URL: {self.base_url}")
        print()
        
        tests = [
            ("Health Check", self.test_health_endpoint),
            ("Models List", self.test_models_endpoint),
            ("Ensemble Load", self.test_ensemble_load_endpoint),
            ("Ensemble Metrics", self.test_ensemble_metrics_endpoint),
            ("Ensemble Prediction", self.test_ensemble_prediction),
            ("Error Handling", self.test_error_handling)
        ]
        
        passed_tests = 0
        total_tests = len(tests)
        
        for test_name, test_func in tests:
            print(f"\n--- Testing: {test_name} ---")
            try:
                if test_func():
                    passed_tests += 1
            except Exception as e:
                print(f"CRITICAL ERROR in {test_name}: {e}")
                self.log_test(test_name, False, f"Critical error: {e}")
        
        # Summary
        print("\n" + "=" * 60)
        print("API TEST SUMMARY")
        print("=" * 60)
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests}")
        print(f"Failed: {total_tests - passed_tests}")
        print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
        
        # Save results
        with open("api_test_results.json", 'w') as f:
            json.dump(self.test_results, f, indent=2)
        
        print("\nAPI test results saved to: api_test_results.json")
        return passed_tests == total_tests

def main():
    """Main function to run API tests"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test ensemble API endpoints")
    parser.add_argument("--url", default="http://localhost:8000", 
                       help="Base URL for the API (default: http://localhost:8000)")
    
    args = parser.parse_args()
    
    tester = APITester(args.url)
    
    print("Testing API for RULEnsemble predict error fix...")
    print("Make sure the backend API is running before starting tests.")
    print("To start the API: python -m backend.api.main")
    print()
    
    success = tester.run_all_tests()
    
    if success:
        print("\n🎉 ALL API TESTS PASSED!")
        return 0
    else:
        print("\n❌ SOME API TESTS FAILED!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
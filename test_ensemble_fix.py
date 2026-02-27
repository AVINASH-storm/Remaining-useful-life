#!/usr/bin/env python3
"""
Comprehensive test script to verify RULEnsemble predict error fix
Tests all components: individual models, ensemble loading, and API integration
"""

import os
import sys
import json
import warnings
import logging
import time
import traceback
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ensemble_test_results.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings to focus on results
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Add project root to path
sys.path.insert(0, os.getcwd())

class EnsembleTestSuite:
    """Comprehensive test suite for RULEnsemble fix"""
    
    def __init__(self):
        self.test_results = {}
        self.start_time = time.time()
    
    def log_test(self, test_name: str, passed: bool, message: str = "", duration: float = 0):
        """Log test result"""
        status = "PASS" if passed else "FAIL"
        log_msg = f"{status}: {test_name}"
        if message:
            log_msg += f" - {message}"
        if duration > 0:
            log_msg += f" ({duration:.2f}s)"
        
        logger.info(log_msg)
        self.test_results[test_name] = {
            "passed": passed,
            "message": message,
            "duration": duration
        }
    
    def test_imports(self):
        """Test that all required modules import successfully"""
        start_time = time.time()
        try:
            from models.ensemble.ensemble import RULEnsemble
            from models.lstm.lstm_model import RULLSTM
            from models.traditional.random_forest import RULRandomForest
            from backend.services.prediction_service import PredictionService
            self.log_test("Module Imports", True, "", time.time() - start_time)
            return True
        except Exception as e:
            self.log_test("Module Imports", False, str(e), time.time() - start_time)
            return False
    
    def test_ensemble_class_methods(self):
        """Test that RULEnsemble class has required methods"""
        start_time = time.time()
        try:
            from models.ensemble.ensemble import RULEnsemble
            
            ensemble = RULEnsemble()
            required_methods = ['predict', 'load_ensemble', 'train_individual_models', 'save_ensemble']
            missing_methods = []
            
            for method in required_methods:
                if not hasattr(ensemble, method):
                    missing_methods.append(method)
            
            if missing_methods:
                self.log_test("Ensemble Class Methods", False, f"Missing methods: {missing_methods}", time.time() - start_time)
                return False
            else:
                self.log_test("Ensemble Class Methods", True, f"All required methods present: {required_methods}", time.time() - start_time)
                return True
        except Exception as e:
            self.log_test("Ensemble Class Methods", False, str(e), time.time() - start_time)
            return False
    
    def test_individual_model_loading(self):
        """Test loading individual LSTM and Random Forest models"""
        start_time = time.time()
        results = {}
        
        try:
            from models.lstm.lstm_model import RULLSTM
            from models.traditional.random_forest import RULRandomForest
            
            # Test LSTM
            lstm_model = RULLSTM()
            lstm_path = "models/ensemble/ensemble_FD001/lstm_ensemble.h5"
            if Path(lstm_path).exists():
                lstm_model.load_model(lstm_path)
                has_predict = hasattr(lstm_model, 'predict')
                results['lstm'] = {'loaded': True, 'has_predict': has_predict}
            else:
                results['lstm'] = {'loaded': False, 'has_predict': False, 'error': 'Model file missing'}
            
            # Test Random Forest
            rf_model = RULRandomForest()
            rf_path = "models/ensemble/ensemble_FD001/random_forest_ensemble.joblib"
            if Path(rf_path).exists():
                rf_model.load_model(rf_path)
                has_predict = hasattr(rf_model, 'predict')
                results['random_forest'] = {'loaded': True, 'has_predict': has_predict}
            else:
                results['random_forest'] = {'loaded': False, 'has_predict': False, 'error': 'Model file missing'}
            
            # Evaluate results
            all_loaded = all(r['loaded'] for r in results.values())
            all_have_predict = all(r.get('has_predict', False) for r in results.values())
            
            if all_loaded and all_have_predict:
                self.log_test("Individual Model Loading", True, "All models loaded with predict method", time.time() - start_time)
                return True
            else:
                errors = []
                for model, result in results.items():
                    if not result['loaded']:
                        errors.append(f"{model}: {result.get('error', 'Failed to load')}")
                    elif not result.get('has_predict', False):
                        errors.append(f"{model}: Missing predict method")
                
                self.log_test("Individual Model Loading", False, "; ".join(errors), time.time() - start_time)
                return False
                
        except Exception as e:
            self.log_test("Individual Model Loading", False, str(e), time.time() - start_time)
            return False
    
    def test_ensemble_loading(self):
        """Test loading the complete ensemble"""
        start_time = time.time()
        try:
            from models.ensemble.ensemble import RULEnsemble
            
            ensemble = RULEnsemble()
            
            # Check that ensemble doesn't have predict method before loading (should have it though)
            has_predict_before = hasattr(ensemble, 'predict')
            
            # Load ensemble
            ensemble.load_ensemble("models/ensemble/ensemble_FD001")
            
            # Check state after loading
            has_predict_after = hasattr(ensemble, 'predict')
            is_trained = ensemble.is_trained
            models_loaded = len(ensemble.models) > 0
            
            if has_predict_after and is_trained and models_loaded:
                self.log_test("Ensemble Loading", True, 
                            f"Predict method: {has_predict_after}, Trained: {is_trained}, Models: {len(ensemble.models)}", 
                            time.time() - start_time)
                return True
            else:
                issues = []
                if not has_predict_after:
                    issues.append("Missing predict method after loading")
                if not is_trained:
                    issues.append("Not marked as trained")
                if not models_loaded:
                    issues.append("No models loaded")
                
                self.log_test("Ensemble Loading", False, "; ".join(issues), time.time() - start_time)
                return False
                
        except Exception as e:
            self.log_test("Ensemble Loading", False, str(e), time.time() - start_time)
            return False
    
    def test_ensemble_prediction(self):
        """Test ensemble prediction with sample data"""
        start_time = time.time()
        try:
            from models.ensemble.ensemble import RULEnsemble
            import pandas as pd
            import numpy as np
            
            ensemble = RULEnsemble()
            ensemble.load_ensemble("models/ensemble/ensemble_FD001")
            
            # Create test data with required columns
            test_data = pd.DataFrame({
                'unit_nr': [1, 1, 1, 1, 1],
                'time_cycle': [1, 2, 3, 4, 5],
                'op_setting_1': [20.0, 20.1, 20.2, 20.1, 20.0],
                'op_setting_2': [0.6, 0.61, 0.59, 0.6, 0.62],
                'op_setting_3': [100.0, 100.1, 99.9, 100.0, 100.2],
                'sensor_2': [517, 518, 516, 519, 515],
                'sensor_3': [595, 596, 594, 597, 593],
                'sensor_4': [1403, 1404, 1402, 1405, 1401],
                'sensor_7': [554, 555, 553, 556, 552],
                'sensor_8': [1368, 1369, 1367, 1370, 1366],
                'sensor_9': [4655, 4656, 4654, 4657, 4653],
                'sensor_11': [47, 48, 46, 49, 45],
                'sensor_12': [521.66, 522.0, 521.3, 522.5, 520.8],
                'sensor_13': [2388.02, 2389.0, 2387.0, 2390.0, 2386.0],
                'sensor_14': [8142.0, 8143.0, 8141.0, 8144.0, 8140.0],
                'sensor_15': [8.4, 8.5, 8.3, 8.6, 8.2],
                'sensor_17': [392.0, 393.0, 391.0, 394.0, 390.0],
                'sensor_20': [30.4, 30.5, 30.3, 30.6, 30.2],
                'sensor_21': [46.0, 46.1, 45.9, 46.2, 45.8]
            })
            
            # Test prediction
            predictions = ensemble.predict(test_data)
            
            if predictions is not None and len(predictions) > 0:
                pred_shape = predictions.shape
                valid_preds = not np.all(np.isnan(predictions))
                
                self.log_test("Ensemble Prediction", True, 
                            f"Shape: {pred_shape}, Valid predictions: {valid_preds}, Sample: {predictions[:3]}", 
                            time.time() - start_time)
                return True
            else:
                self.log_test("Ensemble Prediction", False, "No predictions returned", time.time() - start_time)
                return False
                
        except Exception as e:
            self.log_test("Ensemble Prediction", False, str(e), time.time() - start_time)
            return False
    
    def test_prediction_service(self):
        """Test the prediction service with ensemble"""
        start_time = time.time()
        try:
            from backend.services.prediction_service import PredictionService
            
            service = PredictionService()
            
            # Test loading ensemble through service
            model = service.load_model("FD001", "ensemble")
            
            has_predict = hasattr(model, 'predict')
            is_ensemble = type(model).__name__ == 'RULEnsemble'
            
            if has_predict and is_ensemble:
                self.log_test("Prediction Service", True, 
                            f"Ensemble loaded via service: {is_ensemble}, Has predict: {has_predict}", 
                            time.time() - start_time)
                return True
            else:
                issues = []
                if not is_ensemble:
                    issues.append("Not a RULEnsemble instance")
                if not has_predict:
                    issues.append("Missing predict method")
                
                self.log_test("Prediction Service", False, "; ".join(issues), time.time() - start_time)
                return False
                
        except Exception as e:
            self.log_test("Prediction Service", False, str(e), time.time() - start_time)
            return False
    
    def run_all_tests(self):
        """Run all tests and generate report"""
        logger.info("=" * 60)
        logger.info("STARTING COMPREHENSIVE ENSEMBLE TEST SUITE")
        logger.info("=" * 60)
        
        tests = [
            ("Module Imports", self.test_imports),
            ("Ensemble Class Methods", self.test_ensemble_class_methods),
            ("Individual Model Loading", self.test_individual_model_loading),
            ("Ensemble Loading", self.test_ensemble_loading),
            ("Ensemble Prediction", self.test_ensemble_prediction),
            ("Prediction Service", self.test_prediction_service)
        ]
        
        passed_tests = 0
        total_tests = len(tests)
        
        for test_name, test_func in tests:
            logger.info(f"\n--- Running: {test_name} ---")
            if test_func():
                passed_tests += 1
        
        # Generate summary
        total_duration = time.time() - self.start_time
        logger.info("\n" + "=" * 60)
        logger.info("TEST SUITE SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total Tests: {total_tests}")
        logger.info(f"Passed: {passed_tests}")
        logger.info(f"Failed: {total_tests - passed_tests}")
        logger.info(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
        logger.info(f"Total Duration: {total_duration:.2f}s")
        
        # Detailed results
        logger.info("\nDETAILED RESULTS:")
        for test_name, result in self.test_results.items():
            status = "PASS" if result['passed'] else "FAIL"
            logger.info(f"  {test_name}: {status} ({result['duration']:.2f}s)")
            if not result['passed'] and result['message']:
                logger.info(f"    Error: {result['message']}")
        
        # Save results to file
        results_file = "ensemble_test_results.json"
        with open(results_file, 'w') as f:
            json.dump({
                'summary': {
                    'total_tests': total_tests,
                    'passed': passed_tests,
                    'failed': total_tests - passed_tests,
                    'success_rate': (passed_tests/total_tests)*100,
                    'duration': total_duration
                },
                'results': self.test_results
            }, f, indent=2)
        
        logger.info(f"\nDetailed results saved to: {results_file}")
        
        return passed_tests == total_tests

if __name__ == "__main__":
    test_suite = EnsembleTestSuite()
    success = test_suite.run_all_tests()
    
    if success:
        print("\n🎉 ALL TESTS PASSED - Ensemble fix is working!")
        sys.exit(0)
    else:
        print("\n❌ SOME TESTS FAILED - Check logs for details")
        sys.exit(1)
#!/usr/bin/env python3
"""
Final Validation Script for RULEnsemble Predict Error Fix
Run this script to verify the complete fix is working
"""

import os
import sys
import json
import warnings
import logging
from pathlib import Path

# Configure logging for final validation
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings to focus on validation results
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Add project root to path
sys.path.insert(0, os.getcwd())

class ValidationReport:
    """Generates final validation report"""
    
    def __init__(self):
        self.results = []
        self.start_time = None
        
    def add_result(self, test_name: str, passed: bool, message: str = "", details: dict = None):
        """Add validation result"""
        self.results.append({
            'test_name': test_name,
            'passed': passed,
            'message': message,
            'details': details or {}
        })
        
        status = "✅ PASS" if passed else "❌ FAIL"
        logger.info(f"{status}: {test_name}")
        if message:
            logger.info(f"    {message}")
    
    def generate_report(self):
        """Generate final validation report"""
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r['passed'])
        success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0
        
        report = {
            'validation_summary': {
                'total_tests': total_tests,
                'passed_tests': passed_tests,
                'failed_tests': total_tests - passed_tests,
                'success_rate': success_rate,
                'status': 'PASSED' if success_rate == 100 else 'FAILED'
            },
            'detailed_results': self.results
        }
        
        # Custom JSON encoder to handle numpy types
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.ndarray, np.generic)):
                    return obj.tolist()
                return json.JSONEncoder.default(self, obj)
        
        # Save report
        import numpy as np
        report_file = 'final_validation_report.json'
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, cls=NumpyEncoder)
        
        # Print summary
        print("\n" + "=" * 60)
        print("FINAL VALIDATION REPORT")
        print("=" * 60)
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests}")
        print(f"Failed: {total_tests - passed_tests}")
        print(f"Success Rate: {success_rate:.1f}%")
        print(f"Status: {report['validation_summary']['status']}")
        print(f"\nReport saved to: {report_file}")
        
        return success_rate == 100

def validate_basic_functionality(report: ValidationReport):
    """Validate basic functionality"""
    try:
        # Test 1: Import RULEnsemble
        from models.ensemble.ensemble import RULEnsemble
        report.add_result("Basic Import", True, "RULEnsemble imported successfully")
        
        # Test 2: Create instance
        ensemble = RULEnsemble()
        report.add_result("Instance Creation", True, "RULEnsemble instance created")
        
        # Test 3: Check methods exist
        required_methods = ['predict', 'load_ensemble', 'train_individual_models']
        missing_methods = [m for m in required_methods if not hasattr(ensemble, m)]
        has_all_methods = len(missing_methods) == 0
        report.add_result("Method Availability", has_all_methods, 
                        f"Missing methods: {missing_methods}" if not has_all_methods else "All required methods present")
        
        return True
        
    except Exception as e:
        report.add_result("Basic Functionality", False, str(e))
        return False

def validate_ensemble_loading(report: ValidationReport):
    """Validate ensemble loading functionality"""
    try:
        from models.ensemble.ensemble import RULEnsemble
        
        # Check ensemble files exist
        ensemble_dir = Path("models/ensemble/ensemble_FD001")
        required_files = [
            "ensemble_config.json",
            "lstm_ensemble.h5", 
            "lstm_ensemble.json",
            "lstm_ensemble.scaler.joblib",
            "random_forest_ensemble.joblib",
            "random_forest_ensemble.json"
        ]
        
        missing_files = []
        for file in required_files:
            if not (ensemble_dir / file).exists():
                missing_files.append(file)
        
        files_exist = len(missing_files) == 0
        report.add_result("Ensemble Files Exist", files_exist,
                        f"Missing files: {missing_files}" if not files_exist else "All required files present")
        
        if not files_exist:
            return False
        
        # Test ensemble loading
        ensemble = RULEnsemble()
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        
        # Check loaded state
        is_trained = ensemble.is_trained
        has_models = len(ensemble.models) > 0
        has_predict = hasattr(ensemble, 'predict')
        
        loading_successful = is_trained and has_models and has_predict
        
        report.add_result("Ensemble Loading", loading_successful,
                        f"Trained: {is_trained}, Models: {len(ensemble.models)}, Has predict: {has_predict}")
        
        if not loading_successful:
            return False
        
        # Test individual models in ensemble
        model_status = {}
        for name, model in ensemble.models.items():
            model_has_predict = hasattr(model, 'predict')
            model_is_trained = getattr(model, 'is_trained', False)
            model_status[name] = {
                'has_predict': model_has_predict,
                'is_trained': model_is_trained
            }
        
        all_models_ready = all(m['has_predict'] and m['is_trained'] for m in model_status.values())
        report.add_result("Individual Models Ready", all_models_ready,
                        f"Model status: {model_status}", model_status)
        
        return loading_successful and all_models_ready
        
    except Exception as e:
        report.add_result("Ensemble Loading", False, str(e))
        return False

def validate_ensemble_prediction(report: ValidationReport):
    """Validate ensemble prediction functionality"""
    try:
        from models.ensemble.ensemble import RULEnsemble
        import pandas as pd
        import numpy as np
        
        # Load ensemble
        ensemble = RULEnsemble()
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        
        # Create comprehensive test data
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
        
        # Validate predictions
        has_predictions = predictions is not None
        correct_shape = predictions.shape[0] == len(test_data)
        has_valid_values = not np.all(np.isnan(predictions))
        has_positive_values = np.all(predictions[~np.isnan(predictions)] > 0)
        
        prediction_successful = has_predictions and correct_shape and has_valid_values and has_positive_values
        
        report.add_result("Ensemble Prediction", prediction_successful,
                        f"Shape: {predictions.shape if has_predictions else 'None'}, "
                        f"Valid: {has_valid_values}, Positive: {has_positive_values}",
                        {
                            'predictions_shape': list(predictions.shape) if has_predictions else None,
                            'sample_predictions': predictions[:3].tolist() if has_predictions else None,
                            'has_nan_values': bool(np.any(np.isnan(predictions))) if has_predictions else None
                        })
        
        return prediction_successful
        
    except Exception as e:
        report.add_result("Ensemble Prediction", False, str(e))
        return False

def validate_prediction_service(report: ValidationReport):
    """Validate prediction service integration"""
    try:
        from backend.services.prediction_service import PredictionService
        
        # Create prediction service
        service = PredictionService()
        
        # Load ensemble through service
        model = service.load_model("FD001", "ensemble")
        
        # Validate loaded model
        is_ensemble = type(model).__name__ == 'RULEnsemble'
        has_predict = hasattr(model, 'predict')
        is_trained = getattr(model, 'is_trained', False)
        
        service_integration_successful = is_ensemble and has_predict and is_trained
        
        report.add_result("Prediction Service Integration", service_integration_successful,
                        f"Type: {type(model).__name__}, Has predict: {has_predict}, Trained: {is_trained}")
        
        return service_integration_successful
        
    except Exception as e:
        report.add_result("Prediction Service Integration", False, str(e))
        return False

def validate_error_handling(report: ValidationReport):
    """Validate error handling scenarios"""
    try:
        from models.ensemble.ensemble import RULEnsemble
        import pandas as pd
        
        ensemble = RULEnsemble()
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        
        error_handled_properly = True
        error_results = {}
        
        # Test 1: Empty DataFrame
        try:
            empty_df = pd.DataFrame()
            ensemble.predict(empty_df)
            error_results['empty_dataframe'] = 'Failed to raise error'
        except Exception as e:
            error_results['empty_dataframe'] = f"Correctly raised error: {type(e).__name__}"
        
        # Test 2: Invalid columns
        try:
            invalid_df = pd.DataFrame({'invalid_column': [1, 2, 3]})
            ensemble.predict(invalid_df)
            error_results['invalid_columns'] = 'Failed to raise error'
        except Exception as e:
            error_results['invalid_columns'] = f"Correctly raised error: {type(e).__name__}"
        
        # Test 3: Prediction on untrained ensemble (test by resetting is_trained)
        original_state = ensemble.is_trained
        ensemble.is_trained = False
        try:
            test_df = pd.DataFrame({'unit_nr': [1], 'time_cycle': [1], 'sensor_2': [500]})
            ensemble.predict(test_df)
            error_results['untrained_ensemble'] = 'Failed to raise error'
        except Exception as e:
            error_results['untrained_ensemble'] = f"Correctly raised error: {type(e).__name__}"
        finally:
            ensemble.is_trained = original_state
        
        # Check if errors were handled properly
        proper_error_handling = all('Correctly raised error' in msg for msg in error_results.values())
        
        report.add_result("Error Handling", proper_error_handling,
                        "All error scenarios handled properly" if proper_error_handling else "Some error scenarios not handled",
                        error_results)
        
        return proper_error_handling
        
    except Exception as e:
        report.add_result("Error Handling", False, str(e))
        return False

def main():
    """Run final validation"""
    print("=" * 60)
    print("FINAL VALIDATION FOR RULENSEMBLE PREDICT ERROR FIX")
    print("=" * 60)
    
    report = ValidationReport()
    
    # Run all validation tests
    validations = [
        ("Basic Functionality", validate_basic_functionality),
        ("Ensemble Loading", validate_ensemble_loading),
        ("Ensemble Prediction", validate_ensemble_prediction),
        ("Prediction Service", validate_prediction_service),
        ("Error Handling", validate_error_handling)
    ]
    
    all_passed = True
    for validation_name, validation_func in validations:
        logger.info(f"\n--- Running: {validation_name} ---")
        try:
            result = validation_func(report)
            if not result:
                all_passed = False
        except Exception as e:
            logger.error(f"Validation {validation_name} crashed: {e}")
            report.add_result(validation_name, False, f"Validation crashed: {e}")
            all_passed = False
    
    # Generate final report
    success = report.generate_report()
    
    # Final message
    if success:
        print("\n🎉 FINAL VALIDATION PASSED!")
        print("✅ RULEnsemble predict error fix is working correctly")
        print("✅ All functionality validated and ready for production")
        return 0
    else:
        print("\n❌ FINAL VALIDATION FAILED!")
        print("🔧 Some issues need to be addressed before production")
        return 1

if __name__ == "__main__":
    sys.exit(main())
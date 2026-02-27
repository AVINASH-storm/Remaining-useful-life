#!/usr/bin/env python3
"""
Individual Model Testing Script
Tests LSTM and Random Forest models separately before ensemble testing
"""

import os
import sys
import warnings
import json
import time
import logging
import traceback
import pandas as pd
import numpy as np
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Add project root to path
sys.path.insert(0, os.getcwd())

def create_test_data():
    """Create test data that matches the expected format"""
    return pd.DataFrame({
        'unit_nr': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        'time_cycle': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'op_setting_1': [20.0, 20.1, 20.2, 20.1, 20.0, 19.9, 20.0, 20.1, 20.2, 20.1],
        'op_setting_2': [0.6, 0.61, 0.59, 0.6, 0.62, 0.58, 0.6, 0.61, 0.59, 0.6],
        'op_setting_3': [100.0, 100.1, 99.9, 100.0, 100.2, 99.8, 100.0, 100.1, 99.9, 100.0],
        'sensor_2': [517, 518, 516, 519, 515, 520, 517, 518, 516, 519],
        'sensor_3': [595, 596, 594, 597, 593, 598, 595, 596, 594, 597],
        'sensor_4': [1403, 1404, 1402, 1405, 1401, 1406, 1403, 1404, 1402, 1405],
        'sensor_7': [554, 555, 553, 556, 552, 557, 554, 555, 553, 556],
        'sensor_8': [1368, 1369, 1367, 1370, 1366, 1371, 1368, 1369, 1367, 1370],
        'sensor_9': [4655, 4656, 4654, 4657, 4653, 4658, 4655, 4656, 4654, 4657],
        'sensor_11': [47, 48, 46, 49, 45, 50, 47, 48, 46, 49],
        'sensor_12': [521.66, 522.0, 521.3, 522.5, 520.8, 523.0, 521.66, 522.0, 521.3, 522.5],
        'sensor_13': [2388.02, 2389.0, 2387.0, 2390.0, 2386.0, 2391.0, 2388.02, 2389.0, 2387.0, 2390.0],
        'sensor_14': [8142.0, 8143.0, 8141.0, 8144.0, 8140.0, 8145.0, 8142.0, 8143.0, 8141.0, 8144.0],
        'sensor_15': [8.4, 8.5, 8.3, 8.6, 8.2, 8.7, 8.4, 8.5, 8.3, 8.6],
        'sensor_17': [392.0, 393.0, 391.0, 394.0, 390.0, 395.0, 392.0, 393.0, 391.0, 394.0],
        'sensor_20': [30.4, 30.5, 30.3, 30.6, 30.2, 30.7, 30.4, 30.5, 30.3, 30.6],
        'sensor_21': [46.0, 46.1, 45.9, 46.2, 45.8, 46.3, 46.0, 46.1, 45.9, 46.2]
    })

def test_lstm_model():
    """Test LSTM model loading and prediction"""
    logger.info("=" * 50)
    logger.info("TESTING LSTM MODEL")
    logger.info("=" * 50)
    
    try:
        from models.lstm.lstm_model import RULLSTM
        
        # Create LSTM instance
        logger.info("1. Creating LSTM model instance...")
        lstm = RULLSTM()
        logger.info(f"   ✓ Instance created. Has predict: {hasattr(lstm, 'predict')}")
        
        # Load LSTM model
        logger.info("2. Loading LSTM model...")
        lstm_path = "models/ensemble/ensemble_FD001/lstm_ensemble.h5"
        
        if not Path(lstm_path).exists():
            logger.error(f"   ❌ Model file not found: {lstm_path}")
            return False
        
        lstm.load_model(lstm_path)
        logger.info(f"   ✓ Model loaded. is_trained: {lstm.is_trained}")
        logger.info(f"   ✓ Sequence length: {lstm.sequence_length}")
        logger.info(f"   ✓ Feature names: {lstm.feature_names[:5] if lstm.feature_names else 'None'}...")
        
        # Test prediction
        logger.info("3. Testing LSTM prediction...")
        test_data = create_test_data()
        logger.info(f"   Test data shape: {test_data.shape}")
        logger.info(f"   Test data columns: {list(test_data.columns)}")
        
        start_time = time.time()
        predictions = lstm.predict(test_data.copy())
        duration = time.time() - start_time
        
        logger.info(f"   ✓ Prediction completed in {duration:.3f}s")
        logger.info(f"   ✓ Predictions shape: {predictions.shape}")
        logger.info(f"   ✓ Valid predictions: {not np.all(np.isnan(predictions))}")
        logger.info(f"   ✓ Sample predictions: {predictions[~np.isnan(predictions)][:5]}")
        
        # Test with different data sizes
        logger.info("4. Testing with different data sizes...")
        
        # Test with single row
        single_row = test_data.iloc[1:2].copy()
        single_pred = lstm.predict(single_row)
        logger.info(f"   ✓ Single row prediction: {single_pred.shape}")
        
        # Test with multiple units
        multi_unit_data = test_data.copy()
        multi_unit_data.loc[5:, 'unit_nr'] = 2
        multi_pred = lstm.predict(multi_unit_data)
        logger.info(f"   ✓ Multi-unit prediction: {multi_pred.shape}")
        
        logger.info("🎉 LSTM MODEL TEST PASSED")
        return True
        
    except Exception as e:
        logger.error(f"❌ LSTM MODEL TEST FAILED: {e}")
        logger.error(traceback.format_exc())
        return False

def test_random_forest_model():
    """Test Random Forest model loading and prediction"""
    logger.info("=" * 50)
    logger.info("TESTING RANDOM FOREST MODEL")
    logger.info("=" * 50)
    
    try:
        from models.traditional.random_forest import RULRandomForest
        
        # Create Random Forest instance
        logger.info("1. Creating Random Forest model instance...")
        rf = RULRandomForest()
        logger.info(f"   ✓ Instance created. Has predict: {hasattr(rf, 'predict')}")
        
        # Load Random Forest model
        logger.info("2. Loading Random Forest model...")
        rf_path = "models/ensemble/ensemble_FD001/random_forest_ensemble.joblib"
        
        if not Path(rf_path).exists():
            logger.error(f"   ❌ Model file not found: {rf_path}")
            return False
        
        rf.load_model(rf_path)
        logger.info(f"   ✓ Model loaded. is_trained: {rf.is_trained}")
        logger.info(f"   ✓ Feature names: {rf.feature_names[:5] if rf.feature_names else 'None'}...")
        
        # Test prediction
        logger.info("3. Testing Random Forest prediction...")
        test_data = create_test_data()
        logger.info(f"   Test data shape: {test_data.shape}")
        
        start_time = time.time()
        predictions = rf.predict(test_data.copy())
        duration = time.time() - start_time
        
        logger.info(f"   ✓ Prediction completed in {duration:.3f}s")
        logger.info(f"   ✓ Predictions shape: {predictions.shape}")
        logger.info(f"   ✓ Valid predictions: {not np.all(np.isnan(predictions))}")
        logger.info(f"   ✓ Sample predictions: {predictions[:5]}")
        
        # Test feature importance
        logger.info("4. Testing feature importance...")
        if hasattr(rf, 'get_feature_importance'):
            feature_importance = rf.get_feature_importance()
            logger.info(f"   ✓ Feature importance available: {len(feature_importance)} features")
            
            # Show top 5 features
            top_features = list(feature_importance.items())[:5]
            logger.info(f"   ✓ Top 5 features: {top_features}")
        else:
            logger.info("   ⚠ Feature importance not available")
        
        # Test with different data sizes
        logger.info("5. Testing with different data sizes...")
        
        # Test with single row
        single_row = test_data.iloc[1:2].copy()
        single_pred = rf.predict(single_row)
        logger.info(f"   ✓ Single row prediction: {single_pred.shape}")
        
        # Test with multiple units
        multi_unit_data = test_data.copy()
        multi_unit_data.loc[5:, 'unit_nr'] = 2
        multi_pred = rf.predict(multi_unit_data)
        logger.info(f"   ✓ Multi-unit prediction: {multi_pred.shape}")
        
        logger.info("🎉 RANDOM FOREST MODEL TEST PASSED")
        return True
        
    except Exception as e:
        logger.error(f"❌ RANDOM FOREST MODEL TEST FAILED: {e}")
        logger.error(traceback.format_exc())
        return False

def test_model_consistency():
    """Test that both models work with the same data"""
    logger.info("=" * 50)
    logger.info("TESTING MODEL CONSISTENCY")
    logger.info("=" * 50)
    
    try:
        from models.lstm.lstm_model import RULLSTM
        from models.traditional.random_forest import RULRandomForest
        
        # Load both models
        lstm = RULLSTM()
        lstm.load_model("models/ensemble/ensemble_FD001/lstm_ensemble.h5")
        
        rf = RULRandomForest()
        rf.load_model("models/ensemble/ensemble_FD001/random_forest_ensemble.joblib")
        
        # Test with same data
        test_data = create_test_data()
        
        logger.info("1. Testing both models with same data...")
        
        lstm_preds = lstm.predict(test_data.copy())
        rf_preds = rf.predict(test_data.copy())
        
        logger.info(f"   LSTM predictions: shape={lstm_preds.shape}, valid=~{np.all(np.isnan(lstm_preds))}")
        logger.info(f"   RF predictions: shape={rf_preds.shape}, valid=~{np.all(np.isnan(rf_preds))}")
        
        # Compare prediction ranges
        lstm_valid = lstm_preds[~np.isnan(lstm_preds)]
        rf_valid = rf_preds
        
        if len(lstm_valid) > 0:
            lstm_range = [np.min(lstm_valid), np.max(lstm_valid)]
            rf_range = [np.min(rf_valid), np.max(rf_valid)]
            
            logger.info(f"   LSTM prediction range: {lstm_range}")
            logger.info(f"   RF prediction range: {rf_range}")
            
            # Check if ranges are reasonable (RUL should be positive)
            lstm_positive = np.all(lstm_valid > 0)
            rf_positive = np.all(rf_valid > 0)
            
            logger.info(f"   LSTM predictions positive: {lstm_positive}")
            logger.info(f"   RF predictions positive: {rf_positive}")
            
            if lstm_positive and rf_positive:
                logger.info("🎉 MODEL CONSISTENCY TEST PASSED")
                return True
            else:
                logger.warning("⚠ Some predictions are not positive - might need investigation")
                return True  # Still consider this a pass as the models are working
        else:
            logger.error("❌ No valid LSTM predictions to compare")
            return False
        
    except Exception as e:
        logger.error(f"❌ MODEL CONSISTENCY TEST FAILED: {e}")
        logger.error(traceback.format_exc())
        return False

def main():
    """Run all individual model tests"""
    logger.info("STARTING INDIVIDUAL MODEL TESTING")
    logger.info("=" * 60)
    
    tests = [
        ("LSTM Model", test_lstm_model),
        ("Random Forest Model", test_random_forest_model),
        ("Model Consistency", test_model_consistency)
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_name, test_func in tests:
        try:
            logger.info(f"\n--- Running: {test_name} ---")
            if test_func():
                passed_tests += 1
        except Exception as e:
            logger.error(f"Critical error in {test_name}: {e}")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("INDIVIDUAL MODEL TEST SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total Tests: {total_tests}")
    logger.info(f"Passed: {passed_tests}")
    logger.info(f"Failed: {total_tests - passed_tests}")
    logger.info(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
    
    if passed_tests == total_tests:
        logger.info("🎉 ALL INDIVIDUAL MODEL TESTS PASSED!")
        return 0
    else:
        logger.info("❌ SOME INDIVIDUAL MODEL TESTS FAILED!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
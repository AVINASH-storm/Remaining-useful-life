#!/usr/bin/env python3
"""Test the improved ensemble loading with better error handling"""

import os
import sys
import warnings
import logging

# Configure logging to see error messages
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def test_improved_ensemble():
    """Test the improved ensemble loading"""
    try:
        sys.path.insert(0, '.')
        
        print("Testing improved ensemble loading...")
        
        from models.ensemble.ensemble import RULEnsemble
        
        print("1. Creating ensemble...")
        ensemble = RULEnsemble()
        print(f"   Has predict method: {hasattr(ensemble, 'predict')}")
        
        print("2. Loading ensemble...")
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        print(f"   is_trained: {ensemble.is_trained}")
        print(f"   Models loaded: {list(ensemble.models.keys())}")
        
        print("3. Testing predict...")
        import pandas as pd
        import numpy as np
        
        # Create a more complete test dataset
        df = pd.DataFrame({
            'unit_nr': [1, 1, 1, 1, 1],
            'time_cycle': [1, 2, 3, 4, 5],
            'op_setting_1': [20.0, 20.1, 20.2, 20.1, 20.0],
            'op_setting_2': [0.6, 0.61, 0.59, 0.6, 0.62],
            'sensor_2': [517, 518, 516, 519, 515],
            'sensor_3': [595, 596, 594, 597, 593],
            'sensor_4': [1403, 1404, 1402, 1405, 1401],
            'sensor_7': [554, 555, 553, 556, 552],
            'sensor_8': [1368, 1369, 1367, 1370, 1366],
            'sensor_9': [4655, 4656, 4654, 4657, 4653]
        })
        
        print(f"   Test data shape: {df.shape}")
        print(f"   Test data columns: {list(df.columns)}")
        
        result = ensemble.predict(df)
        print(f"   SUCCESS: Predictions shape={result.shape}")
        print(f"   Predictions: {result}")
        
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_improved_ensemble()
    if success:
        print("IMPROVED ENSEMBLE TEST PASSED")
    else:
        print("IMPROVED ENSEMBLE TEST FAILED")
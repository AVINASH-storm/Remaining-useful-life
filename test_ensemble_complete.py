import os
import sys
import warnings

# Suppress all warnings
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'

# Suppress tensorflow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def test_ensemble_direct():
    """Test ensemble loading and prediction directly"""
    try:
        # Add current directory to path
        sys.path.insert(0, '.')
        
        print("Step 1: Importing RULEnsemble...")
        from models.ensemble.ensemble import RULEnsemble
        print("  Success")
        
        print("Step 2: Creating ensemble instance...")
        ensemble = RULEnsemble()
        print(f"  Success - has predict: {hasattr(ensemble, 'predict')}")
        
        print("Step 3: Loading ensemble from file...")
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        print(f"  Success - is_trained: {ensemble.is_trained}")
        print(f"  Models loaded: {list(ensemble.models.keys())}")
        
        print("Step 4: Checking model attributes after loading...")
        print(f"  Ensemble still has predict: {hasattr(ensemble, 'predict')}")
        
        # Check individual models
        for name, model in ensemble.models.items():
            print(f"  Model {name}: trained={getattr(model, 'is_trained', False)}, has_predict={hasattr(model, 'predict')}")
        
        print("Step 5: Testing predict with minimal data...")
        import pandas as pd
        import numpy as np
        
        # Create minimal data that might work
        df = pd.DataFrame({
            'unit_nr': [1, 1, 1],
            'time_cycle': [1, 2, 3],
            'sensor_2': [500, 510, 520],
            'sensor_3': [600, 610, 620]
        })
        
        print(f"  Test data shape: {df.shape}")
        print(f"  Test data columns: {list(df.columns)}")
        
        result = ensemble.predict(df)
        print(f"  Predict successful: {result}")
        
        return True
        
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_ensemble_direct()
    if success:
        print("ALL TESTS PASSED")
    else:
        print("TESTS FAILED")
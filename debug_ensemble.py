#!/usr/bin/env python3
"""Debug script to reproduce the RULEnsemble predict error"""

import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.append('.')

from models.ensemble.ensemble import RULEnsemble

def test_ensemble_predict():
    """Test if RULEnsemble has predict method after loading"""
    
    print("Creating RULEnsemble instance...")
    ensemble = RULEnsemble()
    
    print(f"RULEnsemble has predict method: {hasattr(ensemble, 'predict')}")
    print(f"RULEnsemble methods: {[method for method in dir(ensemble) if not method.startswith('_')]}")
    
    print("\nAttempting to load ensemble from models/ensemble/ensemble_FD001...")
    try:
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        print("Ensemble loaded successfully")
        print(f"is_trained: {ensemble.is_trained}")
        print(f"Models loaded: {list(ensemble.models.keys())}")
        
        print(f"\nAfter loading - RULEnsemble has predict method: {hasattr(ensemble, 'predict')}")
        
        # Try to call predict with empty DataFrame to see error
        import pandas as pd
        df = pd.DataFrame({'unit_nr': [1], 'time_cycle': [1]})
        try:
            result = ensemble.predict(df)
            print(f"Predict successful: {result}")
        except Exception as e:
            print(f"Predict failed: {e}")
            import traceback
            traceback.print_exc()
            
    except Exception as e:
        print(f"Failed to load ensemble: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_ensemble_predict()
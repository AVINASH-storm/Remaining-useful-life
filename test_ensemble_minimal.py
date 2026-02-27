import warnings
warnings.filterwarnings("ignore")

print("=== Testing ensemble loading ===")

try:
    import sys
    sys.path.append('.')
    
    from models.ensemble.ensemble import RULEnsemble
    
    print("1. Creating ensemble...")
    ensemble = RULEnsemble()
    print(f"   ✓ Created. Has predict: {hasattr(ensemble, 'predict')}")
    
    print("2. Loading ensemble...")
    ensemble.load_ensemble("models/ensemble/ensemble_FD001")
    print(f"   ✓ Loaded. is_trained: {ensemble.is_trained}")
    print(f"   ✓ Models: {list(ensemble.models.keys())}")
    
    print("3. Checking loaded models...")
    for name, model in ensemble.models.items():
        print(f"   Model {name}: trained={getattr(model, 'is_trained', False)}, has_predict={hasattr(model, 'predict')}")
    
    print("4. Testing predict with simple data...")
    import pandas as pd
    df = pd.DataFrame({'unit_nr': [1], 'time_cycle': [1]})
    try:
        result = ensemble.predict(df)
        print(f"   ✓ Predict succeeded: {result}")
    except Exception as e:
        print(f"   ❌ Predict failed: {e}")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("=== Test complete ===")
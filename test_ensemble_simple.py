import warnings
warnings.filterwarnings("ignore")

print("Starting test...")

try:
    from models.ensemble.ensemble import RULEnsemble
    print("✓ RULEnsemble imported successfully")
    
    ensemble = RULEnsemble()
    print(f"✓ RULEnsemble instance created")
    print(f"  Has predict method: {hasattr(ensemble, 'predict')}")
    
    if hasattr(ensemble, 'predict'):
        print(f"  Predict method: {ensemble.predict}")
    
    try:
        print("Attempting to load ensemble...")
        ensemble.load_ensemble("models/ensemble/ensemble_FD001")
        print(f"✓ Ensemble loaded successfully")
        print(f"  is_trained: {ensemble.is_trained}")
        print(f"  Models: {list(ensemble.models.keys())}")
        
        print(f"  Has predict method after loading: {hasattr(ensemble, 'predict')}")
        
        if not hasattr(ensemble, 'predict'):
            print("❌ PREDICT METHOD MISSING AFTER LOADING!")
            print(f"  Available methods: {[m for m in dir(ensemble) if not m.startswith('_')]}")
        else:
            print("✓ Predict method exists after loading")
            
    except Exception as e:
        print(f"❌ Failed to load ensemble: {e}")
        import traceback
        traceback.print_exc()

except Exception as e:
    print(f"❌ Failed to import or create RULEnsemble: {e}")
    import traceback
    traceback.print_exc()

print("Test completed.")
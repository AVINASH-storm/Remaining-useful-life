
try:
    print("Importing models...")
    from models.traditional.random_forest import RULRandomForest
    print("Import successful!")
    model = RULRandomForest()
    print("Model initialized.")
except Exception as e:
    print(f"IMPORT ERROR: {e}")

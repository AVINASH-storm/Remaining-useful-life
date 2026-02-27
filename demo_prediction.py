
import pandas as pd
import numpy as np
from pathlib import Path
from models.traditional.random_forest import RULRandomForest
from shared.utils.data_processing import CMAPSSDataLoader, DataPreprocessor
import sys

def demo_prediction():
    print("--- Model Prediction Demo (FD001) ---")
    
    # 1. Load the Test Data
    print("\n1. Loading Test Data...")
    loader = CMAPSSDataLoader(data_dir="CMAPSSData")
    
    if not Path("CMAPSSData/test_FD001.txt").exists():
         print("Error: CMAPSSData/test_FD001.txt not found. Please ensure data is present.")
         return

    # We load the test data for FD001
    test_df = loader.load_test_data("FD001")
    
    # Let's take data for just one engine (e.g., Engine #1)
    engine_1_data = test_df[test_df['unit_nr'] == 1].copy()
    print(f"Loaded {len(engine_1_data)} cycles of data for Engine #1")

    # 2. Preprocess the Data
    print("\n2. Preprocessing Data...")
    # Note: We rely on the model's internal prepare_features() to handle column selection
    # based on what it learned during training. We do NOT drop constant columns manually here.
    
    # 3. Load the Trained Model
    print("\n3. Loading Trained Model...")
    model = RULRandomForest()
    model_path = "models/random_forest/rf_FD001.joblib"
    
    if not Path(model_path).exists():
        print(f"Error: Model file not found at {model_path}")
        print("Please run the training script first: python scripts/training/train_models.py")
        return

    try:
        model.load_model(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # 4. Make Predictions
    print("\n4. Making Predictions...")
    try:
        predictions = model.predict(engine_1_data)
        
        # 5. Show Results
        print("\n--- Results for Engine #1 ---")
        print(f"Latest Predicted RUL: {predictions[-1]:.2f} cycles")
        
        # Compare with actual RUL if available
        rul_df = loader.load_rul_data("FD001")
        actual_rul = rul_df.iloc[0]['RUL'] # Engine 1 is at index 0
        print(f"Actual RUL (from Truth file): {actual_rul} cycles")
        print(f"Difference: {abs(predictions[-1] - actual_rul):.2f} cycles")
        
    except Exception as e:
        print(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demo_prediction()

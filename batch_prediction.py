
import pandas as pd
import numpy as np
from pathlib import Path
from models.traditional.random_forest import RULRandomForest
from shared.utils.data_processing import CMAPSSDataLoader
import matplotlib.pyplot as plt

def batch_prediction(model_type='random_forest'):
    print(f"--- Batch Prediction for FD001 Test Data ({model_type}) ---")
    
    # 1. Load Data
    loader = CMAPSSDataLoader(data_dir="CMAPSSData")
    test_df = loader.load_test_data("FD001")
    rul_truth = loader.load_rul_data("FD001")
    
    # 2. Load Model
    if model_type == 'ensemble':
        from models.ensemble.ensemble import RULEnsemble
        model = RULEnsemble()
        model_path = "models/ensemble/ensemble_FD001"
        if not Path(model_path).exists():
            print("Error: Trained ensemble model not found.")
            return
        model.load_ensemble(model_path)
        predict_fn = model.predict_ensemble
    else:
        model = RULRandomForest()
        model_path = "models/random_forest/rf_FD001.joblib"
        if not Path(model_path).exists():
            print("Error: Trained model not found.")
            return
        model.load_model(model_path)
        predict_fn = model.predict

    # 3. Make Predictions for each Engine
    print(f"Processing {len(test_df['unit_nr'].unique())} engines...")
    
    results = []
    for unit_id in test_df['unit_nr'].unique():
        unit_data = test_df[test_df['unit_nr'] == unit_id].copy()
        
        # We take the latest state to predict the remaining life
        preds = predict_fn(unit_data)
        prediction = preds[~np.isnan(preds)][-1]
        
        actual = rul_truth.iloc[unit_id-1]['RUL']
        
        results.append({
            'Engine': unit_id,
            'Predicted_RUL': round(float(prediction), 2),
            'Actual_RUL': actual,
            'Error': round(abs(float(prediction) - actual), 2)
        })
    
    # 4. Display Results Summary
    results_df = pd.DataFrame(results)
    print("\n--- Predictions Summary (First 10 Engines) ---")
    print(results_df.head(10).to_string(index=False))
    
    avg_error = results_df['Error'].mean()
    print(f"\nAverage Absolute Error across all engines: {avg_error:.2f} cycles")
    
    # Save results to CSV
    results_df.to_csv("test_predictions_FD001.csv", index=False)
    print("\nFull results saved to 'test_predictions_FD001.csv'")

if __name__ == "__main__":
    import sys
    m_type = 'random_forest'
    if len(sys.argv) > 1:
        m_type = sys.argv[1]
    batch_prediction(model_type=m_type)

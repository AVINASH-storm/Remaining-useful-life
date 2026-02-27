
import pandas as pd
import numpy as np
from pathlib import Path
from models.traditional.random_forest import RULRandomForest
from models.lstm.lstm_model import RULLSTM
from models.ensemble.ensemble import RULEnsemble
from shared.utils.data_processing import CMAPSSDataLoader

def generate_comparison_csv():
    print("--- Generating Comparative Model Results for FD001 ---")
    
    # 1. Load Data
    loader = CMAPSSDataLoader(data_dir="CMAPSSData")
    test_df = loader.load_test_data("FD001")
    rul_truth = loader.load_rul_data("FD001")
    
    # 2. Load Models
    print("Loading models...")
    rf_model = RULRandomForest()
    rf_model.load_model("models/random_forest/rf_FD001.joblib")
    
    lstm_model = RULLSTM()
    lstm_model.load_model("models/lstm/lstm_FD001.h5")
    
    ensemble_model = RULEnsemble()
    ensemble_model.load_ensemble("models/ensemble/ensemble_FD001")
    
    # 3. Predict for each engine
    print(f"Comparing predictions for {len(rul_truth)} engines...")
    
    comparison_data = []
    
    for unit_id in range(1, len(rul_truth) + 1):
        unit_data = test_df[test_df['unit_nr'] == unit_id].copy()
        actual_rul = rul_truth.iloc[unit_id-1]['RUL']
        
        # RF Prediction (Uses full set + rolling)
        rf_val = round(float(rf_model.predict(unit_data.copy())[-1]), 2)
        
        # LSTM Prediction (Uses its saved feature subset)
        lstm_preds = lstm_model.predict(unit_data.copy())
        lstm_val = round(float(lstm_preds[~np.isnan(lstm_preds)][-1]), 2)
        
        # Ensemble Prediction (Handles its own feature management)
        ensemble_preds = ensemble_model.predict_ensemble(unit_data.copy())
        ensemble_val = round(float(ensemble_preds[~np.isnan(ensemble_preds)][-1]), 2)
        
        comparison_data.append({
            'Engine': unit_id,
            'Actual_RUL': actual_rul,
            'RandomForest_Pred': rf_val,
            'LSTM_Pred': lstm_val,
            'Ensemble_Pred': ensemble_val,
            'RF_Error': round(abs(rf_val - actual_rul), 2),
            'LSTM_Error': round(abs(lstm_val - actual_rul), 2),
            'Ensemble_Error': round(abs(ensemble_val - actual_rul), 2)
        })
    
    # 4. Save to CSV
    results_df = pd.DataFrame(comparison_data)
    output_file = "model_comparison_results_FD001.csv"
    results_df.to_csv(output_file, index=False)
    
    print(f"\n--- Comparison Complete ---")
    print(f"Results saved to: {output_file}")
    
    # Summary Statistics
    summary = results_df[['RF_Error', 'LSTM_Error', 'Ensemble_Error']].mean().to_frame(name='Average Absolute Error')
    print("\nSummary Metrics:")
    print(summary)

if __name__ == "__main__":
    try:
        generate_comparison_csv()
    except Exception as e:
        print(f"Error during comparison: {e}")
        import traceback
        traceback.print_exc()

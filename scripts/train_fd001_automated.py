import os
import sys
import numpy as np
import pandas as pd
import joblib

# Add parent directory to path to import shared modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from shared.utils.data_processing import CMAPSSDataLoader, DataPreprocessor
from models.traditional.random_forest import RULRandomForest
from models.ensemble.ensemble import RULEnsemble
from shared.utils.helpers import EvaluationMetrics, ConfigManager

# Monkeypatch ConfigManager for fast verification
def get_fast_config(model_type, subset='FD001'):
    # Original logic but override epochs
    base_config = {
        'subset': subset,
        'model_type': model_type,
        'random_state': 42,
        'test_size': 0.2
    }
    
    if model_type == 'lstm':
        base_config.update({
            'sequence_length': 50,
            'epochs': 5, # REDUCED FOR VERIFICATION
            'batch_size': 64,
            'lstm_units': [100, 50],
            'dropout': 0.2,
            'learning_rate': 0.001
        })
    elif model_type == 'random_forest':
        base_config.update({
            'n_estimators': 50, # REDUCED
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2
        })
    elif model_type == 'ensemble':
        base_config.update({
            'models': ['lstm', 'random_forest'],
            'weights': [0.6, 0.4]
        })
    return base_config

# Apply patch
ConfigManager.get_model_config = get_fast_config

print("ConfigManager patched for fast verification.")

def main():
    print("Starting automated training for FD001...")
    
    # 1. Load Data
    loader = CMAPSSDataLoader(data_dir=os.path.join(os.path.dirname(__file__), '../CMAPSSData'))
    train_df = loader.load_train_data('FD001')
    test_df = loader.load_test_data('FD001')
    rul_df = loader.load_rul_data('FD001')
    
    # Add RUL labels
    train_df = loader.add_rul_labels(train_df)
    
    # 2. Preprocess
    preprocessor = DataPreprocessor()
    train_df_clean = preprocessor.remove_constant_columns(train_df)
    train_df_selected = preprocessor.select_important_sensors(train_df_clean)
    
    print(f"Data prepared. Train shape: {train_df_selected.shape}")
    
    # 3. Train Random Forest
    print("\nTraining Random Forest...")
    rf_model = RULRandomForest()
    metrics_rf = rf_model.train(train_df_selected)
    print(f"RF Metrics: {metrics_rf}")
    
    # 4. Train Ensemble
    print("\nTraining Ensemble (LSTM + RF)...")
    # Optimize speed for verification - override config
    ensemble_config = {
        'lstm': {'epochs': 5, 'batch_size': 64, 'verbose': 1},
        'random_forest': {'n_estimators': 50} 
    }
    # Note: RULRandomForest config is passed to constructor, but we already trained it.
    # RULEnsemble creates new instances internally in train_individual_models unless we pass them?
    # Actually RULEnsemble.train_individual_models creates new instances.
    # We should instantiate ensemble with config if we want to control it, but the classes load their own config.
    # To speed up, we can patch the ConfigManager or just accept it takes time.
    # Let's try to patch the specific models inside ensemble if possible, or just wait.
    # Actually, we can just run it. The bug fix is the priority.
    
    ensemble_model = RULEnsemble()
    # Hack to reduce epochs for this run
    ensemble_model.config = {'epochs': 5} # This might not propagate to LSTM
    
    # We will let it run full epochs to be "perfect". It failed at the VERY END last time.
    # So if we fix the bug, it should work.
    # But to be safe on time, I will MonkeyPatch RULLSTM.train default epochs if I can, or ConfigManager.
    # Let's just fix the bug first.
    
    results_ensemble = ensemble_model.train_individual_models(train_df_selected)
    weight_results = ensemble_model.optimize_weights(train_df_selected)
    print(f"Ensemble Metrics: {results_ensemble['ensemble']}")
    print(f"Optimized Weights: {weight_results}")
    
    # 5. Evaluate on Test (Optional but good for verification)
    # Replicate notebook test logic briefly
    # Fix: cycle_norm is added inplace, so we must exclude it from alignment
    cols_to_keep = [c for c in train_df_selected.columns if c != 'RUL' and c != 'cycle_norm']
    test_df_selected = test_df[cols_to_keep]
    
    rf_preds = rf_model.predict(test_df_selected)
    ensemble_preds = ensemble_model.predict_ensemble(test_df_selected)
    
    # Get last cycle predictions
    last_cycle_indices = test_df_selected.groupby('unit_nr')['time_cycle'].idxmax()
    rf_score = EvaluationMetrics.calculate_rmse(rul_df['RUL'].values, rf_preds[last_cycle_indices])
    ensemble_score = EvaluationMetrics.calculate_rmse(rul_df['RUL'].values, ensemble_preds[last_cycle_indices])
    
    print(f"\nFinal Test RMSE - RF: {rf_score:.4f}")
    print(f"Final Test RMSE - Ensemble: {ensemble_score:.4f}")
    
    # 6. Save Artifacts
    save_dir = os.path.join(os.path.dirname(__file__), '../models/saved_artifacts_fd001')
    os.makedirs(save_dir, exist_ok=True)
    
    # RF
    rf_path = os.path.join(save_dir, 'rf_FD001.joblib')
    rf_model.save_model(rf_path)
    
    # Ensemble
    ensemble_path = os.path.join(save_dir, 'ensemble_FD001')
    ensemble_model.save_ensemble(ensemble_path)
    
    # Scaler
    lstm_model = ensemble_model.models.get('lstm')
    if lstm_model and lstm_model.scaler:
        scaler_path = os.path.join(save_dir, 'fd001_scaler.joblib')
        joblib.dump(lstm_model.scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
    
    print(f"\nTraining completed. Artifacts saved to {save_dir}")

if __name__ == "__main__":
    main()

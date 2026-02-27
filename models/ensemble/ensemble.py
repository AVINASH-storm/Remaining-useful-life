import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path

from models.traditional.random_forest import RULRandomForest
from models.lstm.lstm_model import RULLSTM
from shared.utils.helpers import EvaluationMetrics, ModelUtils, ConfigManager

logger = logging.getLogger(__name__)

class RULEnsemble:
    """Ensemble model combining LSTM and Random Forest predictions"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or ConfigManager.get_model_config('ensemble')
        self.models = {}
        self.weights = self.config.get('weights', [0.6, 0.4])  # LSTM, RF
        self.is_trained = False
        
    def add_model(self, name: str, model) -> None:
        """Add a model to the ensemble"""
        self.models[name] = model
        
    def train_individual_models(self, df: pd.DataFrame, target_col: str = 'RUL') -> Dict[str, Dict]:
        """Train individual models in the ensemble"""
        results = {}
        
        # Train LSTM model
        logger.info("Training LSTM model for ensemble...")
        lstm_model = RULLSTM()
        # Use copy to prevent in-place modification affecting other models
        lstm_metrics = lstm_model.train(df.copy(), target_col)
        self.add_model('lstm', lstm_model)
        results['lstm'] = lstm_metrics
        
        # Train Random Forest model
        logger.info("Training Random Forest model for ensemble...")
        rf_model = RULRandomForest()
        # Use copy to prevent in-place modification
        rf_metrics = rf_model.train(df.copy(), target_col)
        self.add_model('random_forest', rf_model)
        results['random_forest'] = rf_metrics
        
        self.is_trained = True
        
        # Calculate ensemble metrics on validation set
        logger.info(f"Evaluating ensemble...")
        ensemble_metrics = self.evaluate_ensemble(df.copy(), target_col)
        results['ensemble'] = ensemble_metrics
        
        logger.info(f"Ensemble training completed. RMSE: {ensemble_metrics['rmse']:.4f}")
        return results
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Make ensemble predictions"""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before making predictions")
        
        if not self.models:
            raise ValueError("No models loaded in ensemble")
        
        if not hasattr(self, 'weights') or len(self.weights) == 0:
            raise ValueError("Ensemble weights not properly configured")
        
        predictions = []
        
        # Get predictions from each model
        # IMPORTANT: models must not clobber each other's features if they share df
        for i, (name, model) in enumerate(self.models.items()):
            try:
                # Validate model has predict method
                if not hasattr(model, 'predict'):
                    raise AttributeError(f"Model {name} missing predict method")
                
                pred = model.predict(df.copy())
                predictions.append(pred)
                logger.debug(f"Got predictions from {name}: shape={pred.shape}")
                
            except Exception as e:
                logger.error(f"Failed to get predictions from {name}: {str(e)}")
                raise ValueError(f"Prediction failed for model {name}: {str(e)}")
        
        if not predictions:
            raise ValueError("No predictions received from any model")
        
        # Weighted average
        ensemble_pred = np.zeros_like(predictions[0])
        for i, pred in enumerate(predictions):
            if i < len(self.weights):
                ensemble_pred += self.weights[i] * pred
            else:
                logger.warning(f"No weight for model {i}, using equal weight")
                ensemble_pred += pred / len(predictions)
        
        return ensemble_pred
    
    def evaluate_ensemble(self, df: pd.DataFrame, target_col: str = 'RUL', validation_split: float = 0.2) -> Dict[str, float]:
        """Evaluate ensemble performance"""
        # Create validation split
        split_idx = int(len(df) * (1 - validation_split))
        val_df = df.iloc[split_idx:]
        
        # Get ensemble predictions
        y_pred = self.predict(val_df)
        y_true = val_df[target_col].values
        
        # Remove NaN values (from sequence padding)
        mask = ~np.isnan(y_pred)
        y_pred = y_pred[mask]
        y_true = y_true[mask]
        
        return EvaluationMetrics.calculate_all_metrics(y_true, y_pred)
    
    def optimize_weights(self, df: pd.DataFrame, target_col: str = 'RUL') -> Dict[str, float]:
        """Optimize ensemble weights using grid search"""
        logger.info("Optimizing ensemble weights...")
        
        # Create validation split
        split_idx = int(len(df) * (1 - 0.2))
        val_df = df.iloc[split_idx:]
        y_true = val_df[target_col].values
        
        best_weights = self.weights
        best_rmse = float('inf')
        
        # Grid search for optimal weights
        weight_range = np.arange(0.1, 1.0, 0.1)
        
        for lstm_weight in weight_range:
            rf_weight = 1.0 - lstm_weight
            
            # Update weights
            self.weights = [lstm_weight, rf_weight]
            
            # Evaluate
            y_pred = self.predict(val_df)
            mask = ~np.isnan(y_pred)
            y_pred = y_pred[mask]
            y_true_filtered = y_true[mask]
            
            rmse = EvaluationMetrics.calculate_rmse(y_true_filtered, y_pred)
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_weights = [lstm_weight, rf_weight]
        
        self.weights = best_weights
        logger.info(f"Optimal weights: LSTM={best_weights[0]:.1f}, RF={best_weights[1]:.1f}")
        
        return {'lstm_weight': best_weights[0], 'rf_weight': best_weights[1], 'rmse': best_rmse}
    
    def save_ensemble(self, ensemble_path: str) -> None:
        """Save ensemble models and configuration"""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before saving")
        
        ensemble_path = Path(ensemble_path)
        ensemble_path.mkdir(parents=True, exist_ok=True)
        
        # Save individual models
        for name, model in self.models.items():
            model_path = ensemble_path / f"{name}_ensemble.joblib"
            if name == 'lstm':
                model_path = ensemble_path / f"{name}_ensemble.h5"
            model.save_model(str(model_path))
        
        # Save ensemble configuration
        import json
        config = {
            'weights': self.weights,
            'model_names': list(self.models.keys()),
            'is_trained': self.is_trained,
            'config': self.config
        }
        
        config_path = ensemble_path / "ensemble_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Ensemble saved to {ensemble_path}")
    
    def load_ensemble(self, ensemble_path: str) -> None:
        """Load ensemble models and configuration"""
        ensemble_path = Path(ensemble_path)
        
        # Load configuration
        import json
        config_path = ensemble_path / "ensemble_config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.weights = config['weights']
        self.is_trained = config['is_trained']
        self.config = config.get('config', {})
        
        # Load individual models
        self.models = {}
        for name in config['model_names']:
            try:
                if name == 'lstm':
                    model = RULLSTM()
                    model_path = ensemble_path / f"{name}_ensemble.h5"
                else:
                    model = RULRandomForest()
                    model_path = ensemble_path / f"{name}_ensemble.joblib"
                
                model.load_model(str(model_path))
                
                # Validate that the model has predict method
                if not hasattr(model, 'predict'):
                    raise AttributeError(f"Loaded {name} model missing predict method")
                
                self.models[name] = model
                logger.info(f"Successfully loaded {name} model")
                
            except Exception as e:
                logger.error(f"Failed to load {name} model: {str(e)}")
                raise ValueError(f"Failed to load {name} model for ensemble: {str(e)}")
        
        # Validate that ensemble is properly loaded
        if len(self.models) != len(config['model_names']):
            raise ValueError("Not all models were loaded successfully")
        
        logger.info(f"Ensemble loaded successfully from {ensemble_path}")

class EnsembleTrainer:
    """Utility class for training ensemble models"""
    
    def __init__(self, data_dir: str = "data/processed"):
        self.data_dir = Path(data_dir)
        
    def train_all_subsets(self, raw_data_dir: str = "CMAPSSData", subsets: List[str] = None) -> Dict[str, Dict]:
        """Train ensemble models for specified CMAPSS subsets"""
        from shared.utils.data_processing import CMAPSSDataLoader, DataPreprocessor
        
        if subsets is None:
            subsets = ['FD001', 'FD002', 'FD003', 'FD004']
        
        results = {}
        loader = CMAPSSDataLoader(raw_data_dir)
        preprocessor = DataPreprocessor()
        
        for subset in subsets:
            logger.info(f"Training ensemble model for {subset}")
            
            # Load and prepare data
            train_df = loader.load_train_data(subset)
            train_df = preprocessor.remove_constant_columns(train_df)
            train_df = preprocessor.select_important_sensors(train_df)
            train_df = loader.add_rul_labels(train_df)
            
            # Train ensemble
            ensemble = RULEnsemble()
            training_results = ensemble.train_individual_models(train_df)
            
            # Optimize weights
            weight_results = ensemble.optimize_weights(train_df)
            training_results['weight_optimization'] = weight_results
            
            # Save ensemble
            ensemble_path = f"models/ensemble/ensemble_{subset}"
            ensemble.save_ensemble(ensemble_path)
            
            results[subset] = {
                'training_results': training_results,
                'ensemble_path': ensemble_path,
                'final_weights': ensemble.weights
            }
            
            logger.info(f"Completed {subset}: Ensemble RMSE = {training_results['ensemble']['rmse']:.4f}")
        
        return results
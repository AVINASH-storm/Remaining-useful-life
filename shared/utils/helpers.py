import joblib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class ModelUtils:
    """Utilities for model management"""
    
    @staticmethod
    def save_model(model: Any, model_path: str, metadata: Optional[Dict] = None) -> None:
        """Save model and metadata"""
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        joblib.dump(model, model_path)
        
        # Save metadata if provided
        if metadata:
            metadata_path = model_path.with_suffix('.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
    
    @staticmethod
    def load_model(model_path: str) -> Any:
        """Load model from file"""
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return model
    
    @staticmethod
    def load_metadata(model_path: str) -> Dict:
        """Load model metadata"""
        metadata_path = Path(model_path).with_suffix('.json')
        if not metadata_path.exists():
            return {}
        
        with open(metadata_path, 'r') as f:
            return json.load(f)

class EvaluationMetrics:
    """Model evaluation metrics"""
    
    @staticmethod
    def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Square Error"""
        return np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    @staticmethod
    def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Error"""
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error"""
        return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    @staticmethod
    def calculate_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate R-squared score"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate all evaluation metrics"""
        return {
            'rmse': EvaluationMetrics.calculate_rmse(y_true, y_pred),
            'mae': EvaluationMetrics.calculate_mae(y_true, y_pred),
            'mape': EvaluationMetrics.calculate_mape(y_true, y_pred),
            'r2_score': EvaluationMetrics.calculate_r2_score(y_true, y_pred)
        }

class VisualizationUtils:
    """Visualization utilities"""
    
    @staticmethod
    def create_time_series_plot(df: pd.DataFrame, unit_id: int, sensors: List[str]) -> Dict:
        """Create time series plot data for specific unit"""
        unit_data = df[df['unit_nr'] == unit_id].sort_values('time_cycle')
        
        plot_data = {
            'time_cycles': unit_data['time_cycle'].tolist(),
            'rul': unit_data.get('RUL', []).tolist(),
            'sensors': {}
        }
        
        for sensor in sensors:
            if sensor in unit_data.columns:
                plot_data['sensors'][sensor] = unit_data[sensor].tolist()
        
        return plot_data
    
    @staticmethod
    def create_prediction_plot(actual: np.ndarray, predicted: np.ndarray) -> Dict:
        """Create prediction vs actual plot data"""
        return {
            'actual': actual.tolist(),
            'predicted': predicted.tolist(),
            'residuals': (actual - predicted).tolist(),
            'time_points': list(range(len(actual)))
        }
    
    @staticmethod
    def create_feature_importance_plot(feature_names: List[str], importance_scores: np.ndarray) -> Dict:
        """Create feature importance plot data"""
        # Sort by importance
        sorted_indices = np.argsort(importance_scores)[::-1]
        
        return {
            'features': [feature_names[i] for i in sorted_indices],
            'importance': importance_scores[sorted_indices].tolist()
        }

class ConfigManager:
    """Configuration management utilities"""
    
    @staticmethod
    def load_config(config_path: str) -> Dict:
        """Load configuration from JSON file"""
        config_path = Path(config_path)
        if not config_path.exists():
            return {}
        
        with open(config_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def save_config(config: Dict, config_path: str) -> None:
        """Save configuration to JSON file"""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    @staticmethod
    def get_model_config(model_type: str, subset: str = "FD001") -> Dict:
        """Get model configuration based on type and subset"""
        base_config = {
            'subset': subset,
            'model_type': model_type,
            'random_state': 42,
            'test_size': 0.2
        }
        
        if model_type == 'lstm':
            base_config.update({
                'sequence_length': 50,
                'epochs': 100,
                'batch_size': 64,
                'lstm_units': [100, 50],
                'dropout': 0.2,
                'learning_rate': 0.001
            })
        elif model_type == 'random_forest':
            base_config.update({
                'n_estimators': 100,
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
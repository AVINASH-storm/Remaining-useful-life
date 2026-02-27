import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import logging
from pathlib import Path

from shared.utils.helpers import EvaluationMetrics, ModelUtils, ConfigManager

logger = logging.getLogger(__name__)

class RULRandomForest:
    """Random Forest model for RUL prediction"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or ConfigManager.get_model_config('random_forest')
        self.model = None
        self.feature_names = None
        self.is_trained = False
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for Random Forest"""
        
        # 1. Add absolute time signal
        if 'cycle_norm' not in df.columns:
            df['cycle_norm'] = df['time_cycle'] / 500.0

        # 2. Add rolling features (Helpful to reduce error)
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
        for window in [10, 20]:
            for sensor in sensor_columns:
                mean_col = f'{sensor}_rolling_mean_{window}'
                std_col = f'{sensor}_rolling_std_{window}'
                if mean_col not in df.columns:
                    df[mean_col] = df.groupby('unit_nr')[sensor].transform(lambda x: x.rolling(window, min_periods=1).mean())
                if std_col not in df.columns:
                    df[std_col] = df.groupby('unit_nr')[sensor].transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
            
        # --- INFERENCE MODE ---
        if self.feature_names is not None:
             # Create a fresh dataframe with ONLY the required columns
             X_inf = pd.DataFrame(index=df.index)
             for col in self.feature_names:
                 if col in df.columns:
                     X_inf[col] = df[col]
                 else:
                     X_inf[col] = 0.0
             return X_inf[self.feature_names]

        # --- TRAINING MODE ---
        
        # Remove constant columns
        constant_columns = []
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].nunique() <= 1:
                constant_columns.append(col)
        
        df = df.drop(columns=constant_columns)
        
        # Select sensor, rolling, and operational setting columns
        feature_columns = []
        for col in df.columns:
            if col.startswith(('sensor_', 'op_setting_')):
                feature_columns.append(col)
        
        feature_columns.append('cycle_norm')
        
        self.feature_names = feature_columns
        return df[feature_columns]

    def train(self, df: pd.DataFrame, target_col: str = 'RUL') -> Dict[str, float]:
        """Train Random Forest model"""
        logger.info("Training Random Forest model...")
        
        # Prepare features
        X = self.prepare_features(df)
        y = df[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config.get('test_size', 0.2),
            random_state=self.config.get('random_state', 42)
        )
        
        # Initialize and train model (Updated hyperparameters for better accuracy)
        self.model = RandomForestRegressor(
            n_estimators=self.config.get('n_estimators', 200), # Increased trees
            max_depth=self.config.get('max_depth', 15),       # Increased depth
            min_samples_split=self.config.get('min_samples_split', 2),
            min_samples_leaf=self.config.get('min_samples_leaf', 1),
            random_state=self.config.get('random_state', 42),
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        metrics = EvaluationMetrics.calculate_all_metrics(y_test, y_pred)
        
        logger.info(f"Training completed. RMSE: {metrics['rmse']:.4f}")
        return metrics
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X = self.prepare_features(df)
        return self.model.predict(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance"""
        if not self.is_trained or self.feature_names is None:
            return {}
        
        importance_dict = dict(zip(self.feature_names, self.model.feature_importances_))
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    
    def save_model(self, model_path: str) -> None:
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        metadata = {
            'config': self.config,
            'feature_names': self.feature_names,
            'model_type': 'random_forest',
            'is_trained': self.is_trained
        }
        
        ModelUtils.save_model(self.model, model_path, metadata)
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str) -> None:
        """Load trained model"""
        self.model = ModelUtils.load_model(model_path)
        metadata = ModelUtils.load_metadata(model_path)
        
        self.config = metadata.get('config', {})
        self.feature_names = metadata.get('feature_names', [])
        self.is_trained = metadata.get('is_trained', False)
        
        logger.info(f"Model loaded from {model_path}")

class RULRandomForestTrainer:
    """Utility class for training Random Forest models"""
    
    def __init__(self, data_dir: str = "data/processed"):
        self.data_dir = Path(data_dir)
        
    def train_all_subsets(self, raw_data_dir: str = "CMAPSSData", subsets: List[str] = None) -> Dict[str, Dict]:
        """Train models for specified CMAPSS subsets"""
        from shared.utils.data_processing import CMAPSSDataLoader, DataPreprocessor
        
        if subsets is None:
            subsets = ['FD001', 'FD002', 'FD003', 'FD004']
            
        results = {}
        loader = CMAPSSDataLoader(raw_data_dir)
        preprocessor = DataPreprocessor()
        
        for subset in subsets:
            logger.info(f"Training model for {subset}")
            
            # Load and prepare data
            train_df = loader.load_train_data(subset)
            train_df = preprocessor.remove_constant_columns(train_df)
            train_df = preprocessor.select_important_sensors(train_df)
            train_df = loader.add_rul_labels(train_df)
            
            # Train model
            model = RULRandomForest()
            metrics = model.train(train_df)
            
            # Save model
            model_path = f"models/random_forest/rf_{subset}.joblib"
            model.save_model(model_path)
            
            results[subset] = {
                'metrics': metrics,
                'model_path': model_path,
                'feature_importance': model.get_feature_importance()
            }
            
            logger.info(f"Completed {subset}: RMSE = {metrics['rmse']:.4f}")
        
        return results
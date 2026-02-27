import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from typing import Tuple, Dict, Optional, List
import joblib
import logging
from pathlib import Path

from shared.utils.helpers import EvaluationMetrics, ModelUtils, ConfigManager

logger = logging.getLogger(__name__)

class RULLSTM:
    """LSTM model for RUL prediction using time-series data"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or ConfigManager.get_model_config('lstm')
        self.model = None
        self.sequence_length = self.config.get('sequence_length', 50)
        self.n_features = None
        self.feature_names = None
        self.is_trained = False
        self.scaler = None
        
    def build_model(self, input_shape: Tuple[int, int]) -> tf.keras.Model:
        """Build LSTM architecture"""
        model = Sequential()
        
        # LSTM layers
        lstm_units = self.config.get('lstm_units', [100, 50])
        dropout = self.config.get('dropout', 0.2)
        
        for i, units in enumerate(lstm_units):
            return_sequences = i < len(lstm_units) - 1
            
            if i == 0:
                model.add(LSTM(
                    units,
                    return_sequences=return_sequences,
                    input_shape=input_shape,
                    dropout=dropout,
                ))
            else:
                model.add(LSTM(
                    units,
                    return_sequences=return_sequences,
                    dropout=dropout,
                ))
            
            model.add(BatchNormalization())
            model.add(Dropout(dropout))
        
        # Dense layers
        model.add(Dense(50, activation='relu'))
        model.add(Dropout(dropout))
        model.add(Dense(25, activation='relu'))
        model.add(Dense(1, activation='linear'))
        
        # Compile model
        optimizer = Adam(learning_rate=self.config.get('learning_rate', 0.001))
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def prepare_sequences(self, df: pd.DataFrame, target_col: str = 'RUL') -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training or prediction"""
        from shared.utils.data_processing import FeatureEngineer
        
        # Select feature columns
        if self.feature_names is None:
            feature_columns = []
            for col in df.columns:
                if col.startswith(('sensor_', 'op_setting_')):
                    feature_columns.append(col)
            
            # Add absolute time signal (Fixed for robust prediction)
            if 'cycle_norm' not in df.columns:
                df['cycle_norm'] = df['time_cycle'] / 500.0
            
            if 'cycle_norm' not in feature_columns:
                feature_columns.append('cycle_norm')
            self.feature_names = feature_columns
        else:
            feature_columns = self.feature_names
            # Ensure required columns exist
            if 'cycle_norm' not in df.columns:
                df['cycle_norm'] = df['time_cycle'] / 500.0

        # Create sequences
        sequences = []
        targets = []
        
        has_target = target_col in df.columns
        
        for unit in df['unit_nr'].unique():
            unit_data = df[df['unit_nr'] == unit].sort_values('time_cycle')
            
            # Extract features (handling potential missing columns in inference)
            X_unit = pd.DataFrame(index=unit_data.index)
            for col in feature_columns:
                if col in unit_data.columns:
                    X_unit[col] = unit_data[col]
                else:
                    X_unit[col] = 0.0
            
            unit_features = X_unit.values
            
            if has_target:
                unit_targets = unit_data[target_col].values
            
            # Normalize features
            if self.scaler is None:
                from sklearn.preprocessing import StandardScaler
                self.scaler = StandardScaler()
                unit_features = self.scaler.fit_transform(unit_features)
            else:
                unit_features = self.scaler.transform(unit_features)
            
            # Handle sequences shorter than sequence_length (Padding)
            if len(unit_data) < self.sequence_length:
                # Pad with zeros at the beginning
                padding = np.zeros((self.sequence_length - len(unit_data), len(feature_columns)))
                unit_features_padded = np.vstack([padding, unit_features])
                sequences.append(unit_features_padded)
                if has_target:
                    targets.append(unit_targets[-1])
                else:
                    targets.append(0.0)
            else:
                # Create rolling sequences
                for i in range(len(unit_data) - self.sequence_length + 1):
                    sequences.append(unit_features[i:i + self.sequence_length])
                    if has_target:
                        targets.append(unit_targets[i + self.sequence_length - 1])
                    else:
                        targets.append(0.0)
        
        X = np.array(sequences)
        y = np.array(targets)
        
        if len(X.shape) < 3 and len(X) > 0:
             # This handles edge cases where sequence stacking might result in different shapes
             # though with fixed padding it should be fine.
             pass

        self.n_features = X.shape[2] if len(X.shape) == 3 else len(feature_columns)
        return X, y
    
    def train(self, df: pd.DataFrame, target_col: str = 'RUL', validation_split: float = 0.2) -> Dict[str, float]:
        """Train LSTM model"""
        logger.info("Training LSTM model...")
        
        # Prepare sequences
        X, y = self.prepare_sequences(df, target_col)
        
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Build model
        self.model = self.build_model((self.sequence_length, self.n_features))
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7
            )
        ]
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config.get('epochs', 100),
            batch_size=self.config.get('batch_size', 64),
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_val).flatten()
        metrics = EvaluationMetrics.calculate_all_metrics(y_val, y_pred)
        
        logger.info(f"Training completed. RMSE: {metrics['rmse']:.4f}")
        
        # Store training history
        self.training_history = history.history
        
        return metrics
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X, _ = self.prepare_sequences(df)
        predictions = self.model.predict(X).flatten()
        
        # Map predictions back to original data points
        result = np.full(len(df), np.nan)
        idx = 0
        
        for unit in df['unit_nr'].unique():
            # Get indices for this unit
            unit_indices = np.where(df['unit_nr'] == unit)[0]
            unit_length = len(unit_indices)
            
            if unit_length < self.sequence_length:
                # For padded sequences, we have exactly one prediction at the end
                last_idx = unit_indices[-1]
                result[last_idx] = predictions[idx]
                idx += 1
            else:
                # For normal sequences, we have (unit_length - sequence_length + 1) predictions
                num_preds = unit_length - self.sequence_length + 1
                valid_indices = unit_indices[self.sequence_length-1:]
                result[valid_indices] = predictions[idx : idx + num_preds]
                idx += num_preds
        
        return result
    
    def save_model(self, model_path: str) -> None:
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save Keras model
        self.model.save(str(model_path))
        
        # Save metadata and scaler
        metadata = {
            'config': self.config,
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'feature_names': self.feature_names,
            'model_type': 'lstm',
            'is_trained': self.is_trained
        }
        
        metadata_path = model_path.with_suffix('.json')
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save scaler
        if self.scaler:
            scaler_path = model_path.with_suffix('.scaler.joblib')
            joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str) -> None:
        """Load trained model"""
        model_path = Path(model_path)
        
        # Load Keras model (compile=False for faster loading and compatibility)
        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        
        # Load metadata
        metadata_path = model_path.with_suffix('.json')
        import json
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.config = metadata.get('config', {})
            self.sequence_length = metadata.get('sequence_length', 50)
            self.n_features = metadata.get('n_features', None)
            self.feature_names = metadata.get('feature_names', None)
            self.is_trained = metadata.get('is_trained', False)
        
        # Load scaler
        scaler_path = model_path.with_suffix('.scaler.joblib')
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        
        logger.info(f"Model loaded from {model_path}")

class RULLSTMTrainer:
    """Utility class for training LSTM models"""
    
    def __init__(self, data_dir: str = "data/processed"):
        self.data_dir = Path(data_dir)
        
    def train_all_subsets(self, raw_data_dir: str = "CMAPSSData", subsets: List[str] = None) -> Dict[str, Dict]:
        """Train LSTM models for specified CMAPSS subsets"""
        from shared.utils.data_processing import CMAPSSDataLoader, DataPreprocessor
        
        if subsets is None:
            subsets = ['FD001', 'FD002', 'FD003', 'FD004']
        
        results = {}
        loader = CMAPSSDataLoader(raw_data_dir)
        preprocessor = DataPreprocessor()
        
        for subset in subsets:
            logger.info(f"Training LSTM model for {subset}")
            
            # Load and prepare data
            train_df = loader.load_train_data(subset)
            train_df = preprocessor.remove_constant_columns(train_df)
            train_df = preprocessor.select_important_sensors(train_df)
            train_df = loader.add_rul_labels(train_df)
            
            # Train model
            model = RULLSTM()
            metrics = model.train(train_df)
            
            # Save model
            model_path = f"models/lstm/lstm_{subset}.h5"
            model.save_model(model_path)
            
            results[subset] = {
                'metrics': metrics,
                'model_path': model_path,
                'config': model.config
            }
            
            logger.info(f"Completed {subset}: RMSE = {metrics['rmse']:.4f}")
        
        return results
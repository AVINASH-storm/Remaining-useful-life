import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class CMAPSSDataLoader:
    """Load and preprocess NASA CMAPSS dataset"""
    
    def __init__(self, data_dir: str = "CMAPSSData"):
        self.data_dir = Path(data_dir)
        self.column_names = self._get_column_names()
        
    def _get_column_names(self) -> List[str]:
        """Define column names for CMAPSS dataset"""
        columns = ['unit_nr', 'time_cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3']
        sensor_columns = [f'sensor_{i}' for i in range(1, 27)]
        return columns + sensor_columns
    
    def load_train_data(self, subset: str = "FD001") -> pd.DataFrame:
        """Load training data for specific subset"""
        file_path = self.data_dir / f"train_{subset}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"Training data file not found: {file_path}")
        
        df = pd.read_csv(file_path, sep='\s+', header=None, names=self.column_names)
        df['subset'] = subset
        logger.info(f"Loaded training data for {subset}: {df.shape}")
        return df
    
    def load_test_data(self, subset: str = "FD001") -> pd.DataFrame:
        """Load test data for specific subset"""
        file_path = self.data_dir / f"test_{subset}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"Test data file not found: {file_path}")
        
        df = pd.read_csv(file_path, sep='\s+', header=None, names=self.column_names)
        df['subset'] = subset
        logger.info(f"Loaded test data for {subset}: {df.shape}")
        return df
    
    def load_rul_data(self, subset: str = "FD001") -> pd.DataFrame:
        """Load RUL truth data for test set"""
        file_path = self.data_dir / f"RUL_{subset}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"RUL data file not found: {file_path}")
        
        df = pd.read_csv(file_path, sep='\s+', header=None, names=['RUL'])
        df['unit_nr'] = range(1, len(df) + 1)
        df['subset'] = subset
        logger.info(f"Loaded RUL data for {subset}: {df.shape}")
        return df
    
    def add_rul_labels(self, df: pd.DataFrame, max_cycles: Optional[Dict[int, int]] = None) -> pd.DataFrame:
        """Add RUL labels to training data"""
        if max_cycles is None:
            max_cycles = df.groupby('unit_nr')['time_cycle'].max().to_dict()
        
        df['max_cycle'] = df['unit_nr'].map(max_cycles)
        df['RUL'] = df['max_cycle'] - df['time_cycle']
        
        # Clip RUL to maximum value (common practice)
        df['RUL'] = df['RUL'].clip(upper=125)
        
        return df.drop('max_cycle', axis=1)

class FeatureEngineer:
    """Feature engineering for time-series sensor data"""
    
    def __init__(self, sequence_length: int = 50):
        self.sequence_length = sequence_length
        
    def add_rolling_features(self, df: pd.DataFrame, window_sizes: List[int] = [5, 10, 15]) -> pd.DataFrame:
        """Add rolling statistical features"""
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
        
        for window in window_sizes:
            for sensor in sensor_columns:
                df[f'{sensor}_rolling_mean_{window}'] = df.groupby('unit_nr')[sensor].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
                df[f'{sensor}_rolling_std_{window}'] = df.groupby('unit_nr')[sensor].transform(
                    lambda x: x.rolling(window, min_periods=1).std()
                )
        
        return df
    
    def add_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 5, 10]) -> pd.DataFrame:
        """Add lag features"""
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
        
        for lag in lags:
            for sensor in sensor_columns:
                df[f'{sensor}_lag_{lag}'] = df.groupby('unit_nr')[sensor].shift(lag)
        
        return df
    
    def add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend and degradation features"""
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
        
        for sensor in sensor_columns:
            # Linear trend
            df[f'{sensor}_trend'] = df.groupby('unit_nr')[sensor].transform(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0
            )
            
            # Rate of change
            df[f'{sensor}_roc'] = df.groupby('unit_nr')[sensor].diff()
        
        return df
    
    def create_sequences(self, df: pd.DataFrame, target_col: str = 'RUL') -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM model"""
        feature_columns = [col for col in df.columns if col not in ['unit_nr', 'time_cycle', 'RUL', 'subset']]
        
        sequences = []
        targets = []
        
        for unit in df['unit_nr'].unique():
            unit_data = df[df['unit_nr'] == unit].sort_values('time_cycle')
            unit_features = unit_data[feature_columns].values
            unit_targets = unit_data[target_col].values
            
            for i in range(len(unit_data) - self.sequence_length + 1):
                sequences.append(unit_features[i:i + self.sequence_length])
                targets.append(unit_targets[i + self.sequence_length - 1])
        
        return np.array(sequences), np.array(targets)

class DataPreprocessor:
    """Data preprocessing utilities"""
    
    def __init__(self):
        self.scalers = {}
        
    def remove_constant_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove columns with constant values"""
        constant_columns = []
        for col in df.columns:
            if col in ['unit_nr', 'time_cycle']:
                continue
            if df[col].nunique() <= 1:
                constant_columns.append(col)
        
        logger.info(f"Removing constant columns: {constant_columns}")
        return df.drop(columns=constant_columns)
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Normalize numerical features"""
        from sklearn.preprocessing import StandardScaler
        
        numerical_columns = df.select_dtypes(include=[np.number]).columns
        numerical_columns = [col for col in numerical_columns if col not in ['unit_nr', 'time_cycle', 'RUL']]
        
        if fit:
            scaler = StandardScaler()
            df[numerical_columns] = scaler.fit_transform(df[numerical_columns])
            self.scalers['standard'] = scaler
        else:
            if 'standard' in self.scalers:
                df[numerical_columns] = self.scalers['standard'].transform(df[numerical_columns])
        
        return df
    
    def select_important_sensors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select important sensor columns based on variance"""
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
        
        # Calculate variance for each sensor
        sensor_variances = {}
        for sensor in sensor_columns:
            variance = df[sensor].var()
            sensor_variances[sensor] = variance
        
        # Select sensors with variance > threshold
        variance_threshold = 0.001
        important_sensors = [sensor for sensor, var in sensor_variances.items() if var > variance_threshold]
        
        logger.info(f"Selected {len(important_sensors)} important sensors out of {len(sensor_columns)}")
        
        # Keep non-sensor columns and important sensors
        non_sensor_columns = [col for col in df.columns if not col.startswith('sensor_')]
        return df[non_sensor_columns + important_sensors]
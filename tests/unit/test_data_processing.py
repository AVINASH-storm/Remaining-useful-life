import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared.utils.data_processing import CMAPSSDataLoader, FeatureEngineer, DataPreprocessor

class TestDataProcessing:
    """Test data processing utilities"""
    
    def setup_method(self):
        """Setup test data"""
        self.data_dir = Path("CMAPSSData")
        self.loader = CMAPSSDataLoader(str(self.data_dir))
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer(sequence_length=10)
    
    def test_column_names(self):
        """Test column names generation"""
        expected_length = 5 + 26  # 5 basic columns + 26 sensors
        assert len(self.loader.column_names) == expected_length
        assert self.loader.column_names[0] == 'unit_nr'
        assert self.loader.column_names[4] == 'op_setting_3'
        assert self.loader.column_names[-1] == 'sensor_26'
    
    @pytest.mark.skipif(not Path("CMAPSSData/train_FD001.txt").exists(), 
                       reason="Test data not available")
    def test_load_train_data(self):
        """Test training data loading"""
        df = self.loader.load_train_data("FD001")
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert 'unit_nr' in df.columns
        assert 'time_cycle' in df.columns
        assert 'subset' in df.columns
        assert df['subset'].unique()[0] == 'FD001'
    
    @pytest.mark.skipif(not Path("CMAPSSData/test_FD001.txt").exists(), 
                       reason="Test data not available")
    def test_load_test_data(self):
        """Test test data loading"""
        df = self.loader.load_test_data("FD001")
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert 'unit_nr' in df.columns
        assert 'time_cycle' in df.columns
    
    def test_add_rul_labels(self):
        """Test RUL label addition"""
        # Create sample data
        sample_data = pd.DataFrame({
            'unit_nr': [1, 1, 1, 2, 2],
            'time_cycle': [1, 2, 3, 1, 2]
        })
        
        max_cycles = {1: 3, 2: 2}
        df_with_rul = self.loader.add_rul_labels(sample_data, max_cycles)
        
        assert 'RUL' in df_with_rul.columns
        assert df_with_rul['RUL'].tolist() == [2, 1, 0, 1, 0]
    
    def test_remove_constant_columns(self):
        """Test constant column removal"""
        # Create sample data with constant column
        sample_data = pd.DataFrame({
            'unit_nr': [1, 2, 3],
            'sensor_1': [100, 100, 100],  # Constant
            'sensor_2': [200, 201, 202]   # Variable
        })
        
        cleaned_data = self.preprocessor.remove_constant_columns(sample_data)
        
        assert 'sensor_1' not in cleaned_data.columns
        assert 'sensor_2' in cleaned_data.columns
        assert 'unit_nr' in cleaned_data.columns
    
    def test_feature_engineering(self):
        """Test feature engineering"""
        # Create sample time series data
        sample_data = pd.DataFrame({
            'unit_nr': [1] * 20,
            'time_cycle': range(1, 21),
            'sensor_1': np.random.normal(500, 50, 20),
            'sensor_2': np.random.normal(600, 60, 20)
        })
        
        # Test rolling features
        df_with_rolling = self.feature_engineer.add_rolling_features(sample_data, window_sizes=[5])
        
        rolling_cols = [col for col in df_with_rolling.columns if 'rolling' in col]
        assert len(rolling_cols) > 0
        
        # Test lag features
        df_with_lag = self.feature_engineer.add_lag_features(sample_data, lags=[1, 5])
        
        lag_cols = [col for col in df_with_lag.columns if 'lag' in col]
        assert len(lag_cols) > 0
    
    def test_sequence_creation(self):
        """Test sequence creation for LSTM"""
        # Create sample data
        sample_data = pd.DataFrame({
            'unit_nr': [1] * 15,
            'time_cycle': range(1, 16),
            'sensor_1': np.random.normal(500, 50, 15),
            'sensor_2': np.random.normal(600, 60, 15),
            'RUL': range(15, 0, -1)
        })
        
        sequences, targets = self.feature_engineer.create_sequences(sample_data)
        
        assert sequences.shape[0] == 6  # (15 - 10 + 1)
        assert sequences.shape[1] == 10  # sequence length
        assert sequences.shape[2] == 2  # number of features
        assert len(targets) == 6

if __name__ == "__main__":
    pytest.main([__file__])
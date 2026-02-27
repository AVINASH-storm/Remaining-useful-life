
import pandas as pd
import numpy as np

def test_prepare_features():
    # Create mock data
    df = pd.DataFrame({
        'unit_nr': [1, 1, 1, 2, 2],
        'time_cycle': [1, 2, 3, 1, 2],
        'op_setting_1': [10, 10, 10, 20, 20],
        'sensor_1': [0.1, 0.2, 0.3, 0.4, 0.5],
        'sensor_2': [100, 100, 100, 100, 100], # Constant
        'RUL': [10, 9, 8, 5, 4]
    })
    
    # Mimic prepare_features logic
    print("Original Columns:", df.columns)
    
    # Remove constant columns
    constant_columns = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].nunique() <= 1:
            constant_columns.append(col)
    
    print("Constant columns:", constant_columns)
    df = df.drop(columns=constant_columns)
    print("After drop columns:", df.columns)
    
    # Select sensor and operational setting columns
    feature_columns = []
    for col in df.columns:
        if col.startswith(('sensor_', 'op_setting_')):
            feature_columns.append(col)
    
    print("Feature columns initial:", feature_columns)
    
    # Add time-based features
    try:
        df['cycle_norm'] = df.groupby('unit_nr')['time_cycle'].transform(
            lambda x: (x - x.min()) / (x.max() - x.min())
        )
        print("cycle_norm added successfully")
    except Exception as e:
        print("Error adding cycle_norm:", e)
        
    feature_columns.append('cycle_norm')
    print("Feature columns final:", feature_columns)
    print("DF columns final:", df.columns)
    
    try:
        result = df[feature_columns]
        print("Success!")
        print(result.head())
    except KeyError as e:
        print("FAILURE:", e)

if __name__ == "__main__":
    test_prepare_features()

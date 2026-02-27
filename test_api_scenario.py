#!/usr/bin/env python3
"""Reproduce the exact API error scenario"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import sys
sys.path.append('.')

# Test the exact scenario from the API
try:
    from backend.services.prediction_service import PredictionService
    from backend.api.schemas import PredictionRequest, EngineData, OperationalSettings, SensorData
    
    print("✓ Imports successful")
    
    # Create a minimal prediction request like the API would receive
    request = PredictionRequest(
        subset="FD001",
        model_type="ensemble",
        engine_data=[
            EngineData(
                unit_id=1,
                time_cycle=1,
                operational_settings=OperationalSettings(
                    setting_1=20.0,
                    setting_2=0.6,
                    setting_3=100.0
                ),
                sensor_data=[
                    SensorData(sensor_id=2, value=517.0),
                    SensorData(sensor_id=3, value=595.0),
                    SensorData(sensor_id=4, value=1403.0),
                    SensorData(sensor_id=5, value=14.0),
                    SensorData(sensor_id=6, value=21.61),
                    SensorData(sensor_id=7, value=554.0),
                    SensorData(sensor_id=8, value=1368.0),
                    SensorData(sensor_id=9, value=4655.0),
                    SensorData(sensor_id=11, value=47.0),
                    SensorData(sensor_id=12, value=521.66),
                    SensorData(sensor_id=13, value=2388.02),
                    SensorData(sensor_id=14, value=8142.0),
                    SensorData(sensor_id=15, value=8.4),
                    SensorData(sensor_id=16, value=0.03),
                    SensorData(sensor_id=17, value=392.0),
                    SensorData(sensor_id=18, value=2388.0),
                    SensorData(sensor_id=19, value=100.0),
                    SensorData(sensor_id=20, value=30.4),
                    SensorData(sensor_id=21, value=46.0)
                ]
            )
        ]
    )
    
    print("✓ Request created")
    
    # Create prediction service and try to predict
    service = PredictionService()
    print("✓ Prediction service created")
    
    # Try the prediction
    print("Attempting prediction...")
    response = service.predict_rul(request)
    print(f"✓ Prediction successful: {response}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
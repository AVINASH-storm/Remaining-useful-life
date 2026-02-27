from pydantic import ConfigDict
from pydantic_settings import BaseSettings
from typing import List, Optional
import os

class Settings(BaseSettings):
    # API Configuration
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Predictive Maintenance API"
    
    # Data Configuration
    DATA_DIR: str = "data"
    RAW_DATA_DIR: str = "CMAPSSData" # Corrected to existing folder
    PROCESSED_DATA_DIR: str = "data/processed"
    FEATURES_DIR: str = "data/features"
    
    # Model Configuration
    MODELS_DIR: str = "models"
    MODEL_NAMES: List[str] = ["lstm", "random_forest", "ensemble"]
    
    # CMAPSS Dataset Configuration
    DATASET_SUBSETS: List[str] = ["FD001", "FD002", "FD003", "FD004"]
    N_SENSORS: int = 26
    N_SETTINGS: int = 3
    
    # Sequence Configuration for LSTM
    SEQUENCE_LENGTH: int = 50
    PREDICTION_HORIZON: int = 30
    
    # Training Configuration
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    LSTM_EPOCHS: int = 100
    LSTM_BATCH_SIZE: int = 64
    
    # API Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Frontend Configuration
    FRONTEND_HOST: str = "localhost"
    FRONTEND_PORT: int = 8501
    
    # Pydantic V2 Configuration
    model_config = ConfigDict(env_file=".env", extra="ignore")

settings = Settings()
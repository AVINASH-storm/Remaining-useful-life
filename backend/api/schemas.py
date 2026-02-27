from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime

class SensorData(BaseModel):
    """Sensor data model"""
    sensor_id: str
    value: float
    timestamp: Optional[datetime] = None
    model_config = ConfigDict(from_attributes=True)

class OperationalSettings(BaseModel):
    """Operational settings model"""
    setting_1: float
    setting_2: float
    setting_3: float
    model_config = ConfigDict(from_attributes=True)

class EngineData(BaseModel):
    """Engine data for prediction"""
    unit_id: int
    time_cycle: int
    operational_settings: OperationalSettings
    sensor_data: List[SensorData]
    model_config = ConfigDict(from_attributes=True)

class PredictionRequest(BaseModel):
    """Request model for RUL prediction"""
    subset: str = Field(..., description="Dataset subset (FD001-FD004)")
    model_type: str = Field(default="ensemble", description="Model type: lstm, random_forest, ensemble")
    engine_data: List[EngineData] = Field(..., description="Time-series engine data")
    model_config = ConfigDict(from_attributes=True)

class PredictionResponse(BaseModel):
    """Response model for RUL prediction"""
    predictions: List[float] = Field(..., description="RUL predictions")
    confidence_scores: List[float] = Field(..., description="Confidence scores")
    model_info: Dict[str, Any] = Field(..., description="Model information")
    processing_time: float = Field(..., description="Processing time in seconds")
    model_config = ConfigDict(from_attributes=True)

class ModelInfo(BaseModel):
    """Model information"""
    name: str
    type: str
    subset: str
    metrics: Dict[str, float]
    last_trained: Optional[datetime] = None
    is_active: bool = True
    model_config = ConfigDict(from_attributes=True)

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    version: str
    models_loaded: List[str]
    model_config = ConfigDict(from_attributes=True)

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    message: str
    timestamp: datetime
    model_config = ConfigDict(from_attributes=True)

class MetricsResponse(BaseModel):
    """Model performance metrics response"""
    model_metrics: Dict[str, Dict[str, float]]
    comparison_metrics: Dict[str, float]
    last_updated: datetime
    model_config = ConfigDict(from_attributes=True)
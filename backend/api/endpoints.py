from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any
import logging
from datetime import datetime

from backend.api.schemas import (
    PredictionRequest, PredictionResponse, ModelInfo, 
    HealthResponse, MetricsResponse, ErrorResponse
)
from backend.services.prediction_service import PredictionService

logger = logging.getLogger(__name__)

router = APIRouter()
prediction_service = PredictionService()

@router.post("/predict", response_model=PredictionResponse)
async def predict_rul(request: PredictionRequest):
    """Make RUL predictions for engine data"""
    try:
        logger.info(f"Received prediction request for {request.subset} using {request.model_type}")
        
        # Validate request
        if request.subset not in ['FD001', 'FD002', 'FD003', 'FD004']:
            raise HTTPException(status_code=400, detail="Invalid subset. Must be one of: FD001, FD002, FD003, FD004")
        
        if request.model_type not in ['lstm', 'random_forest', 'ensemble']:
            raise HTTPException(status_code=400, detail="Invalid model_type. Must be one of: lstm, random_forest, ensemble")
        
        # Make prediction
        response = prediction_service.predict_rul(request)
        
        logger.info(f"Prediction completed in {response.processing_time:.2f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models", response_model=List[ModelInfo])
async def get_available_models():
    """Get list of available models"""
    try:
        available_models = prediction_service.get_available_models()
        
        model_list = []
        for model_info in available_models:
            model_list.append(ModelInfo(
                name=model_info['name'],
                type=model_info['type'],
                subset=model_info['subset'],
                metrics={},  # Will be populated separately
                is_active=model_info['is_loaded']
            ))
        
        return model_list
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models/{subset}/{model_type}/metrics", response_model=Dict[str, float])
async def get_model_metrics(subset: str, model_type: str):
    """Get performance metrics for a specific model"""
    try:
        if subset not in ['FD001', 'FD002', 'FD003', 'FD004']:
            raise HTTPException(status_code=400, detail="Invalid subset")
        
        if model_type not in ['lstm', 'random_forest', 'ensemble']:
            raise HTTPException(status_code=400, detail="Invalid model_type")
        
        metrics = prediction_service.get_model_metrics(subset, model_type)
        return metrics
        
    except Exception as e:
        logger.error(f"Failed to get metrics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        available_models = prediction_service.get_available_models()
        loaded_models = [m['name'] for m in available_models if m['is_loaded']]
        
        return HealthResponse(
            status="healthy",
            timestamp=datetime.now(),
            version="1.0.0",
            models_loaded=loaded_models
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now(),
            version="1.0.0",
            models_loaded=[]
        )

@router.get("/metrics", response_model=MetricsResponse)
async def get_all_metrics():
    """Get metrics for all available models"""
    try:
        all_metrics = {}
        available_models = prediction_service.get_available_models()
        
        for model_info in available_models:
            subset = model_info['subset']
            model_type = model_info['type']
            model_key = f"{model_type}_{subset}"
            
            metrics = prediction_service.get_model_metrics(subset, model_type)
            all_metrics[model_key] = metrics
        
        # Calculate comparison metrics
        comparison_metrics = {}
        if all_metrics:
            # Best RMSE
            best_rmse = min(metrics.get('rmse', float('inf')) for metrics in all_metrics.values())
            comparison_metrics['best_rmse'] = best_rmse
            
            # Average RMSE
            avg_rmse = sum(metrics.get('rmse', 0) for metrics in all_metrics.values()) / len(all_metrics)
            comparison_metrics['average_rmse'] = avg_rmse
        
        return MetricsResponse(
            model_metrics=all_metrics,
            comparison_metrics=comparison_metrics,
            last_updated=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Failed to get metrics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/models/{subset}/{model_type}/load")
async def load_model(subset: str, model_type: str):
    """Load a specific model"""
    try:
        if subset not in ['FD001', 'FD002', 'FD003', 'FD004']:
            raise HTTPException(status_code=400, detail="Invalid subset")
        
        if model_type not in ['lstm', 'random_forest', 'ensemble']:
            raise HTTPException(status_code=400, detail="Invalid model_type")
        
        model = prediction_service.load_model(subset, model_type)
        
        return {
            "status": "success",
            "message": f"Model {model_type}_{subset} loaded successfully",
            "model_info": prediction_service._get_model_info(model, subset, model_type)
        }
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
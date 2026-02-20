"""
FastAPI application for ML model predictions.

This module provides REST API endpoints for model predictions and health checks.
"""

import os
import sys
import time
import logging
from typing import Dict, Any, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import mlflow

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from predict import ModelPredictor, ModelNotFoundError, ValidationError, PredictionError

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MLOps Model API",
    description="REST API for machine learning model predictions",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
predictor: Optional[ModelPredictor] = None
start_time = time.time()


# Pydantic models for request/response validation
class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint."""
    features: Dict[str, float] = Field(..., description="Feature values for prediction")
    return_probabilities: bool = Field(False, description="Whether to return class probabilities")
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": {
                    "feature_1": 1.5,
                    "feature_2": 2.3,
                    "feature_3": 0.8
                },
                "return_probabilities": True
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""
    prediction: int = Field(..., description="Predicted class")
    probabilities: Optional[Dict[str, float]] = Field(None, description="Class probabilities")
    model_version: str = Field(..., description="Model version used for prediction")
    prediction_id: str = Field(..., description="Unique prediction identifier")
    timestamp: str = Field(..., description="ISO 8601 timestamp")


class HealthResponse(BaseModel):
    """Response schema for health endpoint."""
    status: str = Field(..., description="Service status: 'healthy' or 'unhealthy'")
    model_name: str = Field(..., description="Name of loaded model")
    model_version: Optional[str] = Field(None, description="Version of loaded model")
    model_stage: str = Field(..., description="Stage of loaded model")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
    timestamp: str = Field(..., description="ISO 8601 timestamp")


class ErrorResponse(BaseModel):
    """Response schema for errors."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    global predictor
    
    logger.info("Starting up MLOps Model API...")
    
    # Get configuration from environment variables
    model_name = os.getenv('MODEL_NAME', 'ml-model')
    model_stage = os.getenv('MODEL_STAGE', 'Production')
    mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
    
    logger.info(f"Configuration:")
    logger.info(f"  Model Name: {model_name}")
    logger.info(f"  Model Stage: {model_stage}")
    logger.info(f"  MLflow URI: {mlflow_uri}")
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(mlflow_uri)
    
    # Initialize predictor
    try:
        predictor = ModelPredictor(model_name, model_stage)
        predictor.load_model()
        logger.info("Model loaded successfully")
    except ModelNotFoundError as e:
        logger.error(f"Failed to load model: {e}")
        logger.warning("API will start but predictions will fail until model is available")
        predictor = ModelPredictor(model_name, model_stage)
    except Exception as e:
        logger.error(f"Unexpected error during startup: {e}")
        predictor = ModelPredictor(model_name, model_stage)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns service status and model information.
    """
    uptime = time.time() - start_time
    
    if predictor is None:
        return HealthResponse(
            status="unhealthy",
            model_name="unknown",
            model_version=None,
            model_stage="unknown",
            model_loaded=False,
            uptime_seconds=uptime,
            timestamp=datetime.utcnow().isoformat()
        )
    
    model_loaded = predictor.model is not None
    status_str = "healthy" if model_loaded else "unhealthy"
    
    return HealthResponse(
        status=status_str,
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        model_stage=predictor.model_stage,
        model_loaded=model_loaded,
        uptime_seconds=uptime,
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Prediction endpoint.
    
    Accepts feature values and returns model predictions.
    
    Args:
        request: Prediction request with features
        
    Returns:
        Prediction response with results
        
    Raises:
        HTTPException: If prediction fails
    """
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor not initialized"
        )
    
    if predictor.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    try:
        # Prepare input data
        input_data = {
            'features': request.features,
            'return_probabilities': request.return_probabilities
        }
        
        # Generate prediction
        result = predictor.predict(input_data)
        
        # Generate unique prediction ID
        prediction_id = f"pred_{int(time.time() * 1000)}"
        
        # Prepare response
        response = PredictionResponse(
            prediction=result['prediction'],
            probabilities=result.get('probabilities'),
            model_version=result['model_version'],
            prediction_id=prediction_id,
            timestamp=datetime.utcnow().isoformat()
        )
        
        return response
        
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except PredictionError as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "MLOps Model API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors."""
    return {
        "error": "Not Found",
        "detail": "The requested resource was not found"
    }


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors."""
    return {
        "error": "Internal Server Error",
        "detail": "An unexpected error occurred"
    }


if __name__ == "__main__":
    import uvicorn
    
    # Get configuration
    host = os.getenv('API_HOST', '0.0.0.0')
    port = int(os.getenv('API_PORT', '8000'))
    
    # Run server
    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )

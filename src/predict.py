"""
Prediction service for loading models and generating predictions.

This module provides the ModelPredictor class for loading models from
MLflow Model Registry and generating predictions.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelNotFoundError(Exception):
    """Exception raised when model cannot be found in registry."""
    pass


class ValidationError(Exception):
    """Exception raised when input validation fails."""
    pass


class PredictionError(Exception):
    """Exception raised when prediction fails."""
    pass


class ModelPredictor:
    """Handles model loading and prediction generation."""
    
    def __init__(self, model_name: str, model_stage: str = 'Production'):
        """
        Initialize predictor with model from registry.
        
        Args:
            model_name: Name of the model in MLflow Model Registry
            model_stage: Model stage to load ('Production', 'Staging', 'None')
        """
        self.model_name = model_name
        self.model_stage = model_stage
        self.model = None
        self.model_version = None
        self.scaler = StandardScaler()
        
        logger.info(f"Initialized ModelPredictor for model: {model_name}, stage: {model_stage}")
    
    def load_model(self) -> None:
        """
        Load model from MLflow Model Registry.
        
        Raises:
            ModelNotFoundError: If model cannot be found or loaded
        """
        try:
            logger.info(f"Loading model: {self.model_name} (stage: {self.model_stage})")
            
            # Construct model URI
            model_uri = f"models:/{self.model_name}/{self.model_stage}"
            
            # Load model
            self.model = mlflow.sklearn.load_model(model_uri)
            
            # Get model version info
            client = mlflow.tracking.MlflowClient()
            model_versions = client.get_latest_versions(self.model_name, stages=[self.model_stage])
            
            if model_versions:
                self.model_version = model_versions[0].version
                logger.info(f"Successfully loaded model version: {self.model_version}")
            else:
                logger.warning("Could not retrieve model version information")
            
        except Exception as e:
            error_msg = f"Failed to load model {self.model_name}: {str(e)}"
            logger.error(error_msg)
            raise ModelNotFoundError(error_msg)
    
    def preprocess_input(self, raw_input: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess raw input using training pipeline.
        
        Args:
            raw_input: Dictionary of feature names and values
            
        Returns:
            Preprocessed feature array
            
        Raises:
            ValidationError: If input validation fails
        """
        try:
            # Expected features (should match training data)
            expected_features = ['feature_1', 'feature_2']
            
            # Check for optional feature_3
            if 'feature_3' in raw_input:
                expected_features.append('feature_3')
            
            # Validate required features
            missing_features = [f for f in expected_features if f not in raw_input]
            if missing_features:
                raise ValidationError(f"Missing required features: {missing_features}")
            
            # Extract features in correct order
            features = [raw_input[f] for f in expected_features]
            
            # Convert to numpy array
            X = np.array(features).reshape(1, -1)
            
            # Apply standard scaling (matching training preprocessing)
            X_scaled = self.scaler.fit_transform(X)
            
            return X_scaled
            
        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(f"Input preprocessing failed: {str(e)}")
    
    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate prediction and return formatted result.
        
        Args:
            input_data: Dictionary containing 'features' and optional 'return_probabilities'
            
        Returns:
            Dictionary with prediction results
            
        Raises:
            PredictionError: If prediction fails
            ValidationError: If input validation fails
        """
        if self.model is None:
            raise PredictionError("Model not loaded. Call load_model() first.")
        
        try:
            # Extract features and options
            features = input_data.get('features', {})
            return_probabilities = input_data.get('return_probabilities', False)
            
            # Preprocess input
            X = self.preprocess_input(features)
            
            # Generate prediction
            prediction = self.model.predict(X)[0]
            
            # Prepare result
            result = {
                'prediction': int(prediction),
                'model_version': self.model_version or 'unknown'
            }
            
            # Add probabilities if requested
            if return_probabilities and hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X)[0]
                result['probabilities'] = {
                    str(i): float(prob) for i, prob in enumerate(probabilities)
                }
            
            logger.info(f"Generated prediction: {prediction}")
            return result
            
        except (ValidationError, PredictionError):
            raise
        except Exception as e:
            raise PredictionError(f"Prediction failed: {str(e)}")
    
    def predict_batch(self, input_batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate predictions for batch of inputs.
        
        Args:
            input_batch: List of input dictionaries
            
        Returns:
            List of prediction result dictionaries
            
        Raises:
            PredictionError: If batch prediction fails
        """
        if self.model is None:
            raise PredictionError("Model not loaded. Call load_model() first.")
        
        try:
            logger.info(f"Processing batch of {len(input_batch)} inputs")
            results = []
            
            for i, input_data in enumerate(input_batch):
                try:
                    result = self.predict(input_data)
                    results.append(result)
                except Exception as e:
                    logger.error(f"Error processing input {i}: {str(e)}")
                    results.append({
                        'error': str(e),
                        'input_index': i
                    })
            
            logger.info(f"Batch prediction completed: {len(results)} results")
            return results
            
        except Exception as e:
            raise PredictionError(f"Batch prediction failed: {str(e)}")


def main():
    """Example usage of ModelPredictor."""
    import os
    
    # Configuration
    model_name = os.getenv('MODEL_NAME', 'ml-model')
    model_stage = os.getenv('MODEL_STAGE', 'Production')
    mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(mlflow_uri)
    
    # Create predictor
    predictor = ModelPredictor(model_name, model_stage)
    
    # Load model
    try:
        predictor.load_model()
    except ModelNotFoundError as e:
        logger.error(f"Could not load model: {e}")
        return
    
    # Example prediction
    test_input = {
        'features': {
            'feature_1': 1.5,
            'feature_2': 2.3,
            'feature_3': 0.8
        },
        'return_probabilities': True
    }
    
    try:
        result = predictor.predict(test_input)
        logger.info(f"Prediction result: {result}")
    except (ValidationError, PredictionError) as e:
        logger.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()

"""
Model definitions and factory for MLOps Pipeline.

This module provides model classes and a factory function for creating
different types of machine learning models.
"""

import logging
from typing import Dict, Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

logger = logging.getLogger(__name__)


class MLModel:
    """Base model class with training and prediction interface."""
    
    def __init__(self, hyperparameters: Dict[str, Any]):
        """
        Initialize model with hyperparameters.
        
        Args:
            hyperparameters: Dictionary of model hyperparameters
        """
        self.hyperparameters = hyperparameters
        self.model = None
        self._validate_hyperparameters()
    
    def _validate_hyperparameters(self):
        """Validate hyperparameters. Override in subclasses."""
        pass
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train the model on provided data.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        if self.model is None:
            raise ValueError("Model not initialized")
        
        logger.info(f"Training {self.__class__.__name__} with {len(X_train)} samples")
        self.model.fit(X_train, y_train)
        logger.info("Training completed")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions for input data.
        
        Args:
            X: Input features
            
        Returns:
            Predicted labels
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Generate prediction probabilities for input data.
        
        Args:
            X: Input features
            
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise NotImplementedError("Model does not support probability predictions")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model and return metrics dictionary.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        logger.info("Evaluation metrics:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics


class LogisticRegressionModel(MLModel):
    """Logistic Regression model implementation."""
    
    def __init__(self, hyperparameters: Dict[str, Any]):
        super().__init__(hyperparameters)
        
        # Extract hyperparameters with defaults
        C = hyperparameters.get('C', 1.0)
        max_iter = hyperparameters.get('max_iter', 1000)
        random_state = hyperparameters.get('random_state', 42)
        
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state
        )
        logger.info(f"Initialized LogisticRegression with C={C}, max_iter={max_iter}")
    
    def _validate_hyperparameters(self):
        """Validate logistic regression hyperparameters."""
        if 'C' in self.hyperparameters and self.hyperparameters['C'] <= 0:
            raise ValueError("C must be positive")
        if 'max_iter' in self.hyperparameters and self.hyperparameters['max_iter'] <= 0:
            raise ValueError("max_iter must be positive")


class RandomForestModel(MLModel):
    """Random Forest model implementation."""
    
    def __init__(self, hyperparameters: Dict[str, Any]):
        super().__init__(hyperparameters)
        
        # Extract hyperparameters with defaults
        n_estimators = hyperparameters.get('n_estimators', 100)
        max_depth = hyperparameters.get('max_depth', None)
        min_samples_split = hyperparameters.get('min_samples_split', 2)
        random_state = hyperparameters.get('random_state', 42)
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )
        logger.info(f"Initialized RandomForest with n_estimators={n_estimators}, max_depth={max_depth}")
    
    def _validate_hyperparameters(self):
        """Validate random forest hyperparameters."""
        if 'n_estimators' in self.hyperparameters and self.hyperparameters['n_estimators'] <= 0:
            raise ValueError("n_estimators must be positive")
        if 'max_depth' in self.hyperparameters and self.hyperparameters['max_depth'] is not None:
            if self.hyperparameters['max_depth'] <= 0:
                raise ValueError("max_depth must be positive or None")


class GradientBoostingModel(MLModel):
    """Gradient Boosting model implementation."""
    
    def __init__(self, hyperparameters: Dict[str, Any]):
        super().__init__(hyperparameters)
        
        # Extract hyperparameters with defaults
        n_estimators = hyperparameters.get('n_estimators', 100)
        learning_rate = hyperparameters.get('learning_rate', 0.1)
        max_depth = hyperparameters.get('max_depth', 3)
        random_state = hyperparameters.get('random_state', 42)
        
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state
        )
        logger.info(f"Initialized GradientBoosting with n_estimators={n_estimators}, learning_rate={learning_rate}")
    
    def _validate_hyperparameters(self):
        """Validate gradient boosting hyperparameters."""
        if 'n_estimators' in self.hyperparameters and self.hyperparameters['n_estimators'] <= 0:
            raise ValueError("n_estimators must be positive")
        if 'learning_rate' in self.hyperparameters and self.hyperparameters['learning_rate'] <= 0:
            raise ValueError("learning_rate must be positive")
        if 'max_depth' in self.hyperparameters and self.hyperparameters['max_depth'] <= 0:
            raise ValueError("max_depth must be positive")


def create_model(model_type: str, hyperparameters: Dict[str, Any]) -> MLModel:
    """
    Factory function to create model instances.
    
    Args:
        model_type: Type of model to create ('logistic_regression', 'random_forest', 'gradient_boosting')
        hyperparameters: Dictionary of model hyperparameters
        
    Returns:
        Initialized model instance
        
    Raises:
        ValueError: If model_type is not supported
    """
    model_registry = {
        'logistic_regression': LogisticRegressionModel,
        'random_forest': RandomForestModel,
        'gradient_boosting': GradientBoostingModel
    }
    
    if model_type not in model_registry:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported types: {list(model_registry.keys())}"
        )
    
    logger.info(f"Creating model of type: {model_type}")
    model_class = model_registry[model_type]
    return model_class(hyperparameters)

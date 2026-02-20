"""
Training orchestration with MLflow tracking for MLOps Pipeline.

This module provides functions for training models with experiment tracking,
metrics logging, and model registration in MLflow.
"""

import argparse
import logging
import os
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import preprocess_pipeline
from model import create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """
    Configure MLflow tracking server and experiment.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    logger.info(f"Setting up MLflow with tracking URI: {tracking_uri}")
    mlflow.set_tracking_uri(tracking_uri)
    
    # Create or get experiment
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
            logger.info(f"Created new experiment: {experiment_name} (ID: {experiment_id})")
        else:
            experiment_id = experiment.experiment_id
            logger.info(f"Using existing experiment: {experiment_name} (ID: {experiment_id})")
        
        mlflow.set_experiment(experiment_name)
    except Exception as e:
        logger.error(f"Error setting up MLflow: {e}")
        raise


def log_metrics(metrics: Dict[str, float]) -> None:
    """
    Log evaluation metrics to current MLflow run.
    
    Args:
        metrics: Dictionary of metric names and values
    """
    logger.info("Logging metrics to MLflow")
    for metric_name, metric_value in metrics.items():
        mlflow.log_metric(metric_name, metric_value)
        logger.info(f"  {metric_name}: {metric_value:.4f}")


def log_artifacts(artifact_paths: List[str]) -> None:
    """
    Log artifact files to current MLflow run.
    
    Args:
        artifact_paths: List of file paths to log as artifacts
    """
    logger.info("Logging artifacts to MLflow")
    for artifact_path in artifact_paths:
        if os.path.exists(artifact_path):
            mlflow.log_artifact(artifact_path)
            logger.info(f"  Logged artifact: {artifact_path}")
        else:
            logger.warning(f"  Artifact not found: {artifact_path}")


def register_model(model_name: str, run_id: str) -> str:
    """
    Register trained model in MLflow Model Registry.
    
    Args:
        model_name: Name for the registered model
        run_id: MLflow run ID containing the model
        
    Returns:
        Model version string
    """
    logger.info(f"Registering model: {model_name}")
    
    try:
        model_uri = f"runs:/{run_id}/model"
        model_details = mlflow.register_model(model_uri, model_name)
        version = model_details.version
        logger.info(f"Model registered successfully as version {version}")
        return str(version)
    except Exception as e:
        logger.error(f"Error registering model: {e}")
        raise


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: str = "confusion_matrix.png") -> str:
    """
    Generate and save confusion matrix plot.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_path: Path to save the plot
        
    Returns:
        Path to saved plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    
    logger.info(f"Confusion matrix saved to {output_path}")
    return output_path


def train_model(
    data_path: str,
    model_type: str,
    hyperparameters: Dict[str, Any],
    experiment_name: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> str:
    """
    Train model and log to MLflow.
    
    Args:
        data_path: Path to training data CSV
        model_type: Type of model to train
        hyperparameters: Model hyperparameters
        experiment_name: MLflow experiment name
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        MLflow run_id
    """
    logger.info("=" * 60)
    logger.info("Starting model training")
    logger.info("=" * 60)
    
    # Start MLflow run
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run ID: {run_id}")
        
        # Log parameters
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("data_path", data_path)
        
        for param_name, param_value in hyperparameters.items():
            mlflow.log_param(param_name, param_value)
        
        logger.info("Logged hyperparameters to MLflow")
        
        # Preprocess data
        logger.info("Preprocessing data...")
        df = preprocess_pipeline(data_path)
        
        # Split features and target
        if 'target' not in df.columns:
            raise ValueError("Dataset must contain 'target' column")
        
        X = df.drop('target', axis=1).values
        y = df['target'].values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        
        # Create and train model
        logger.info(f"Creating {model_type} model...")
        model = create_model(model_type, hyperparameters)
        
        logger.info("Training model...")
        model.train(X_train, y_train)
        
        # Evaluate model
        logger.info("Evaluating model...")
        metrics = model.evaluate(X_test, y_test)
        
        # Log metrics
        log_metrics(metrics)
        
        # Generate and log confusion matrix
        y_pred = model.predict(X_test)
        cm_path = plot_confusion_matrix(y_test, y_pred)
        log_artifacts([cm_path])
        
        # Log model
        logger.info("Logging model to MLflow...")
        mlflow.sklearn.log_model(model.model, "model")
        
        # Clean up temporary files
        if os.path.exists(cm_path):
            os.remove(cm_path)
        
        logger.info("=" * 60)
        logger.info("Training completed successfully")
        logger.info(f"Run ID: {run_id}")
        logger.info("=" * 60)
        
        return run_id


def main():
    """Main function for command-line execution."""
    parser = argparse.ArgumentParser(description="Train ML model with MLflow tracking")
    parser.add_argument("--data", type=str, required=True, help="Path to training data CSV")
    parser.add_argument("--model-type", type=str, default="random_forest",
                       choices=["logistic_regression", "random_forest", "gradient_boosting"],
                       help="Type of model to train")
    parser.add_argument("--experiment-name", type=str, default="ml-experiment",
                       help="MLflow experiment name")
    parser.add_argument("--tracking-uri", type=str, default="http://localhost:5000",
                       help="MLflow tracking server URI")
    parser.add_argument("--n-estimators", type=int, default=100,
                       help="Number of estimators (for tree-based models)")
    parser.add_argument("--max-depth", type=int, default=None,
                       help="Maximum tree depth")
    parser.add_argument("--learning-rate", type=float, default=0.1,
                       help="Learning rate (for gradient boosting)")
    parser.add_argument("--register-model", action="store_true",
                       help="Register model in MLflow Model Registry")
    parser.add_argument("--model-name", type=str, default="ml-model",
                       help="Name for registered model")
    
    args = parser.parse_args()
    
    # Setup MLflow
    setup_mlflow(args.tracking_uri, args.experiment_name)
    
    # Prepare hyperparameters
    hyperparameters = {
        "random_state": 42
    }
    
    if args.model_type in ["random_forest", "gradient_boosting"]:
        hyperparameters["n_estimators"] = args.n_estimators
        if args.max_depth is not None:
            hyperparameters["max_depth"] = args.max_depth
    
    if args.model_type == "gradient_boosting":
        hyperparameters["learning_rate"] = args.learning_rate
    
    # Train model
    run_id = train_model(
        data_path=args.data,
        model_type=args.model_type,
        hyperparameters=hyperparameters,
        experiment_name=args.experiment_name
    )
    
    # Register model if requested
    if args.register_model:
        register_model(args.model_name, run_id)


if __name__ == "__main__":
    main()

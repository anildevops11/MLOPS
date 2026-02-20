"""
Data preprocessing module for MLOps Pipeline.

This module provides functions for loading, validating, and transforming
raw training data for machine learning models.
"""

import logging
from typing import Tuple, List, Dict, Any
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load raw CSV data from file path.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame containing the loaded data
        
    Raises:
        ValueError: If file path is invalid or file cannot be read
    """
    try:
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Successfully loaded {len(df)} rows and {len(df.columns)} columns")
        return df
    except FileNotFoundError:
        raise ValueError(f"File not found: {file_path}")
    except pd.errors.EmptyDataError:
        raise ValueError(f"File is empty: {file_path}")
    except Exception as e:
        raise ValueError(f"Error loading data from {file_path}: {str(e)}")


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate data schema and quality.
    
    Args:
        df: DataFrame to validate
        
    Returns:
        Tuple of (is_valid, error_messages)
        - is_valid: True if data passes all validation checks
        - error_messages: List of validation error messages
    """
    errors = []
    
    # Check if DataFrame is empty
    if df.empty:
        errors.append("DataFrame is empty")
        return False, errors
    
    # Check for required columns (assuming feature_1, feature_2, target as minimum)
    required_columns = ['feature_1', 'feature_2', 'target']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
    
    # Check data types
    if 'feature_1' in df.columns and not pd.api.types.is_numeric_dtype(df['feature_1']):
        errors.append("Column 'feature_1' must be numeric type")
    
    if 'feature_2' in df.columns and not pd.api.types.is_numeric_dtype(df['feature_2']):
        errors.append("Column 'feature_2' must be numeric type")
    
    if 'target' in df.columns and not pd.api.types.is_numeric_dtype(df['target']):
        errors.append("Column 'target' must be numeric type")
    
    # Log validation results
    if errors:
        logger.warning(f"Data validation failed with {len(errors)} errors")
        for error in errors:
            logger.warning(f"  - {error}")
    else:
        logger.info("Data validation passed")
    
    return len(errors) == 0, errors


def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """
    Handle missing values using specified strategy.
    
    Args:
        df: DataFrame with potential missing values
        strategy: Strategy for handling missing values ('mean', 'median', 'drop')
        
    Returns:
        DataFrame with missing values handled
        
    Raises:
        ValueError: If strategy is not supported
    """
    if strategy not in ['mean', 'median', 'drop']:
        raise ValueError(f"Unsupported strategy: {strategy}. Use 'mean', 'median', or 'drop'")
    
    # Count missing values before processing
    missing_before = df.isnull().sum().sum()
    logger.info(f"Found {missing_before} missing values")
    
    if missing_before == 0:
        logger.info("No missing values to handle")
        return df.copy()
    
    df_processed = df.copy()
    
    if strategy == 'drop':
        df_processed = df_processed.dropna()
        logger.info(f"Dropped {len(df) - len(df_processed)} rows with missing values")
    elif strategy == 'mean':
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df_processed[col].isnull().any():
                mean_value = df_processed[col].mean()
                df_processed[col].fillna(mean_value, inplace=True)
                logger.info(f"Filled missing values in '{col}' with mean: {mean_value:.4f}")
    elif strategy == 'median':
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df_processed[col].isnull().any():
                median_value = df_processed[col].median()
                df_processed[col].fillna(median_value, inplace=True)
                logger.info(f"Filled missing values in '{col}' with median: {median_value:.4f}")
    
    missing_after = df_processed.isnull().sum().sum()
    logger.info(f"Missing values after processing: {missing_after}")
    
    return df_processed


def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering transformations.
    
    Args:
        df: DataFrame with raw features
        
    Returns:
        DataFrame with transformed features
    """
    logger.info("Applying feature transformations")
    df_transformed = df.copy()
    
    # Identify numeric columns (excluding target if present)
    feature_columns = [col for col in df_transformed.columns if col != 'target']
    numeric_columns = df_transformed[feature_columns].select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_columns:
        # Apply standard scaling to numeric features
        scaler = StandardScaler()
        df_transformed[numeric_columns] = scaler.fit_transform(df_transformed[numeric_columns])
        logger.info(f"Applied standard scaling to {len(numeric_columns)} numeric columns")
    
    return df_transformed


def preprocess_pipeline(file_path: str, missing_value_strategy: str = 'mean') -> pd.DataFrame:
    """
    Complete preprocessing pipeline from raw data to model-ready data.
    
    Args:
        file_path: Path to raw CSV file
        missing_value_strategy: Strategy for handling missing values
        
    Returns:
        Preprocessed DataFrame ready for model training
        
    Raises:
        ValueError: If file cannot be loaded
        DataValidationError: If data validation fails
    """
    logger.info("=" * 60)
    logger.info("Starting preprocessing pipeline")
    logger.info("=" * 60)
    
    # Step 1: Load data
    df = load_data(file_path)
    logger.info(f"Step 1/4: Loaded data - Shape: {df.shape}")
    
    # Step 2: Validate data
    is_valid, errors = validate_data(df)
    if not is_valid:
        raise DataValidationError(f"Data validation failed: {errors}")
    logger.info("Step 2/4: Data validation passed")
    
    # Step 3: Handle missing values
    df = handle_missing_values(df, strategy=missing_value_strategy)
    logger.info(f"Step 3/4: Handled missing values - Shape: {df.shape}")
    
    # Step 4: Transform features
    df = transform_features(df)
    logger.info(f"Step 4/4: Transformed features - Shape: {df.shape}")
    
    # Log preprocessing statistics
    logger.info("=" * 60)
    logger.info("Preprocessing Statistics:")
    logger.info(f"  Final shape: {df.shape}")
    logger.info(f"  Columns: {list(df.columns)}")
    logger.info(f"  Missing values: {df.isnull().sum().sum()}")
    logger.info("=" * 60)
    logger.info("Preprocessing pipeline completed successfully")
    
    return df

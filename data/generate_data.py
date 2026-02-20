"""
Generate synthetic training data for MLOps Pipeline.

This script creates a sample dataset with features and binary target.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic classification dataset
X, y = make_classification(
    n_samples=1000,
    n_features=3,
    n_informative=2,
    n_redundant=1,
    n_classes=2,
    random_state=42,
    flip_y=0.1  # Add some noise
)

# Create DataFrame
df = pd.DataFrame(X, columns=['feature_1', 'feature_2', 'feature_3'])
df['target'] = y

# Add some missing values randomly (5% of data)
mask = np.random.random(df.shape) < 0.05
df = df.mask(mask)

# Save to CSV
output_path = 'raw.csv'
df.to_csv(output_path, index=False)

print(f"Generated synthetic dataset:")
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Missing values: {df.isnull().sum().sum()}")
print(f"  Target distribution:")
print(f"    Class 0: {(y == 0).sum()}")
print(f"    Class 1: {(y == 1).sum()}")
print(f"\nSaved to: {output_path}")

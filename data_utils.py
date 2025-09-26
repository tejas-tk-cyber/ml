"""
Data utilities for loading, preprocessing, and managing datasets.

This module provides functions for common data operations in machine learning
workflows including data loading, cleaning, and preprocessing.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import make_classification, load_iris


def load_data(file_path=None, dataset_type='sample'):
    """
    Load data from various sources.
    
    Args:
        file_path (str, optional): Path to data file
        dataset_type (str): Type of dataset to load ('sample', 'iris', or 'file')
        
    Returns:
        tuple: (X, y) feature matrix and target vector
    """
    if dataset_type == 'sample':
        # Generate a sample dataset
        X, y = make_classification(
            n_samples=1000,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            n_classes=2,
            random_state=42
        )
        return X, y
    
    elif dataset_type == 'iris':
        # Load the iris dataset
        iris = load_iris()
        return iris.data, iris.target
    
    elif dataset_type == 'file' and file_path:
        # Load from file
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_path)
            else:
                raise ValueError("Unsupported file format")
            
            # Assume last column is target
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            return X, y
            
        except Exception as e:
            raise ValueError(f"Error loading data from {file_path}: {str(e)}")
    
    else:
        raise ValueError("Invalid dataset_type or missing file_path")


def preprocess_data(X, y=None, scale_features=True, encode_labels=True):
    """
    Preprocess data for machine learning.
    
    Args:
        X: Feature matrix
        y: Target vector (optional)
        scale_features (bool): Whether to scale features
        encode_labels (bool): Whether to encode string labels
        
    Returns:
        tuple: (X_processed, y_processed, scalers)
    """
    X_processed = X.copy()
    y_processed = y.copy() if y is not None else None
    scalers = {}
    
    # Scale features if requested
    if scale_features:
        scaler = StandardScaler()
        X_processed = scaler.fit_transform(X_processed)
        scalers['feature_scaler'] = scaler
    
    # Encode labels if they are strings
    if y is not None and encode_labels and isinstance(y[0], str):
        label_encoder = LabelEncoder()
        y_processed = label_encoder.fit_transform(y)
        scalers['label_encoder'] = label_encoder
    
    return X_processed, y_processed, scalers


def create_sample_dataset(n_samples=1000, n_features=10, n_classes=2, save_path=None):
    """
    Create a sample dataset for testing and demonstration.
    
    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features
        n_classes (int): Number of classes
        save_path (str, optional): Path to save the dataset
        
    Returns:
        tuple: (X, y) feature matrix and target vector
    """
    # Ensure we have enough informative features for the number of classes
    n_informative = max(2, min(n_features, n_classes + 1))
    n_redundant = max(0, min(n_features - n_informative, n_features // 4))
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=n_classes,
        random_state=42
    )
    
    if save_path:
        # Save as CSV
        df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        df['target'] = y
        df.to_csv(save_path, index=False)
        print(f"Dataset saved to {save_path}")
    
    return X, y


def describe_dataset(X, y):
    """
    Provide a description of the dataset.
    
    Args:
        X: Feature matrix
        y: Target vector
        
    Returns:
        dict: Dataset statistics
    """
    stats = {
        'n_samples': len(X),
        'n_features': X.shape[1] if len(X.shape) > 1 else 1,
        'n_classes': len(np.unique(y)),
        'class_distribution': dict(zip(*np.unique(y, return_counts=True))),
        'feature_means': np.mean(X, axis=0).tolist(),
        'feature_stds': np.std(X, axis=0).tolist()
    }
    
    return stats
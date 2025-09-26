"""
Core ML functionality module.

This module provides basic machine learning capabilities including
model training, prediction, and evaluation.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class MLModel:
    """
    A wrapper class for machine learning models.
    
    Supports multiple algorithms and provides a unified interface
    for training and prediction.
    """
    
    def __init__(self, model_type='random_forest', **kwargs):
        """
        Initialize the ML model.
        
        Args:
            model_type (str): Type of model to use ('random_forest' or 'logistic_regression')
            **kwargs: Additional parameters for the model
        """
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(**kwargs)
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(**kwargs)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train the model on the provided data.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size (float): Proportion of data to use for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            dict: Training results including accuracy and metrics
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate on test set
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'test_size': len(X_test),
            'train_size': len(X_train)
        }
        
        return results
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            numpy.ndarray: Predicted labels
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            numpy.ndarray: Prediction probabilities
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self):
        """
        Get feature importance scores (for tree-based models).
        
        Returns:
            numpy.ndarray: Feature importance scores
            
        Raises:
            ValueError: If model doesn't support feature importance
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        else:
            raise ValueError(f"Model type {self.model_type} doesn't support feature importance")
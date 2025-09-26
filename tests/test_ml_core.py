"""
Basic tests for the ML core functionality.
"""

import unittest
import numpy as np
from ml_core import MLModel
from data_utils import load_data, preprocess_data, create_sample_dataset


class TestMLCore(unittest.TestCase):
    """Test cases for ML core functionality."""
    
    def setUp(self):
        """Set up test data."""
        self.X, self.y = load_data(dataset_type='sample')
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = MLModel(model_type='random_forest')
        self.assertFalse(model.is_trained)
        self.assertEqual(model.model_type, 'random_forest')
    
    def test_model_training(self):
        """Test model training."""
        model = MLModel(model_type='random_forest')
        results = model.train(self.X, self.y)
        
        self.assertTrue(model.is_trained)
        self.assertIn('accuracy', results)
        self.assertIn('classification_report', results)
        self.assertGreater(results['accuracy'], 0.0)
    
    def test_model_prediction(self):
        """Test model prediction."""
        model = MLModel(model_type='random_forest')
        model.train(self.X, self.y)
        
        predictions = model.predict(self.X[:10])
        self.assertEqual(len(predictions), 10)
        
        # Test prediction probabilities
        probabilities = model.predict_proba(self.X[:10])
        self.assertEqual(probabilities.shape[0], 10)
    
    def test_untrained_model_prediction(self):
        """Test that untrained model raises error."""
        model = MLModel(model_type='random_forest')
        
        with self.assertRaises(ValueError):
            model.predict(self.X[:10])
        
        with self.assertRaises(ValueError):
            model.predict_proba(self.X[:10])


class TestDataUtils(unittest.TestCase):
    """Test cases for data utilities."""
    
    def test_load_sample_data(self):
        """Test loading sample data."""
        X, y = load_data(dataset_type='sample')
        
        self.assertEqual(X.shape[0], 1000)  # 1000 samples
        self.assertEqual(X.shape[1], 10)    # 10 features
        self.assertEqual(len(y), 1000)      # 1000 labels
    
    def test_load_iris_data(self):
        """Test loading iris data."""
        X, y = load_data(dataset_type='iris')
        
        self.assertEqual(X.shape[0], 150)   # 150 samples
        self.assertEqual(X.shape[1], 4)     # 4 features
        self.assertEqual(len(y), 150)       # 150 labels
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        X, y = load_data(dataset_type='sample')
        X_processed, y_processed, scalers = preprocess_data(X, y)
        
        # Check that data was scaled (mean should be close to 0)
        self.assertAlmostEqual(np.mean(X_processed), 0, places=1)
        
        # Check that scalers were created
        self.assertIn('feature_scaler', scalers)
    
    def test_create_sample_dataset(self):
        """Test sample dataset creation."""
        X, y = create_sample_dataset(n_samples=100, n_features=5, n_classes=2)
        
        self.assertEqual(X.shape[0], 100)
        self.assertEqual(X.shape[1], 5)
        self.assertEqual(len(np.unique(y)), 2)


if __name__ == '__main__':
    unittest.main()
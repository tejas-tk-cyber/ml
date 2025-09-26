#!/usr/bin/env python3
"""
Example usage of the ML library.

This script demonstrates how to use the ML core functionality
for loading data, training models, and making predictions.
"""

from ml_core import MLModel
from data_utils import load_data, preprocess_data, describe_dataset


def main():
    """Main example function."""
    print("=== ML Library Example ===\n")
    
    # Load sample data
    print("1. Loading sample data...")
    X, y = load_data(dataset_type='sample')
    print(f"   Loaded data with shape: {X.shape}")
    
    # Describe the dataset
    print("\n2. Dataset description:")
    stats = describe_dataset(X, y)
    print(f"   - Samples: {stats['n_samples']}")
    print(f"   - Features: {stats['n_features']}")
    print(f"   - Classes: {stats['n_classes']}")
    print(f"   - Class distribution: {stats['class_distribution']}")
    
    # Preprocess the data
    print("\n3. Preprocessing data...")
    X_processed, y_processed, scalers = preprocess_data(X, y)
    print(f"   - Applied feature scaling: {bool('feature_scaler' in scalers)}")
    
    # Train a Random Forest model
    print("\n4. Training Random Forest model...")
    rf_model = MLModel(model_type='random_forest', n_estimators=100)
    rf_results = rf_model.train(X_processed, y_processed)
    print(f"   - Training accuracy: {rf_results['accuracy']:.4f}")
    print(f"   - Training set size: {rf_results['train_size']}")
    print(f"   - Test set size: {rf_results['test_size']}")
    
    # Train a Logistic Regression model
    print("\n5. Training Logistic Regression model...")
    lr_model = MLModel(model_type='logistic_regression', max_iter=1000)
    lr_results = lr_model.train(X_processed, y_processed)
    print(f"   - Training accuracy: {lr_results['accuracy']:.4f}")
    
    # Make predictions
    print("\n6. Making predictions...")
    sample_X = X_processed[:5]  # First 5 samples
    rf_predictions = rf_model.predict(sample_X)
    lr_predictions = lr_model.predict(sample_X)
    
    print("   Sample predictions:")
    for i in range(5):
        print(f"   - Sample {i+1}: RF={rf_predictions[i]}, LR={lr_predictions[i]}, True={y_processed[i]}")
    
    # Feature importance (for Random Forest)
    print("\n7. Feature importance (Random Forest):")
    feature_importance = rf_model.get_feature_importance()
    top_features = sorted(enumerate(feature_importance), key=lambda x: x[1], reverse=True)[:5]
    
    for i, (feature_idx, importance) in enumerate(top_features):
        print(f"   - Feature {feature_idx}: {importance:.4f}")
    
    print("\n=== Example completed successfully! ===")


if __name__ == "__main__":
    main()
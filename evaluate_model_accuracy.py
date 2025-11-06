#!/usr/bin/env python3
"""
Script to evaluate the model's accuracy on training, validation, and test datasets
"""

import tensorflow as tf  # pyright: ignore[reportAttributeAccessIssue]
import numpy as np
import os

def evaluate_model_on_datasets():
    """Evaluate the trained model on all datasets"""
    print("Loading CIFAR-10 dataset...")
    
    # Load CIFAR-10 dataset
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()  # pyright: ignore[reportAttributeAccessIssue]
    
    # Normalize the data
    x_train_full = x_train_full / 255.0
    x_test = x_test / 255.0
    
    # Split training data into training and validation sets
    # Using the same split as in the image_classifier.py file
    from sklearn.model_selection import train_test_split
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
    )
    
    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")
    print(f"Test samples: {len(x_test)}")
    
    # Try to load the trained model
    model = None
    model_name = None
    
    # Try to load the improved model first (as it's likely the most recent)
    if os.path.exists('image_classifier_model_improved.h5'):
        try:
            model = tf.keras.models.load_model('image_classifier_model_improved.h5')  # pyright: ignore[reportAttributeAccessIssue]
            model_name = "Improved Model"
            print(f"Loaded {model_name} successfully!")
        except Exception as e:
            print(f"Failed to load improved model: {e}")
    
    # If improved model not available, try the original model
    if model is None and os.path.exists('image_classifier_model.h5'):
        try:
            model = tf.keras.models.load_model('image_classifier_model.h5')  # pyright: ignore[reportAttributeAccessIssue]
            model_name = "Original Model"
            print(f"Loaded {model_name} successfully!")
        except Exception as e:
            print(f"Failed to load original model: {e}")
    
    if model is None:
        print("No trained model found. Please train a model first.")
        return
    
    print(f"\n=== Model Accuracy on Each Dataset ===")
    
    # Evaluate on training set
    print("Evaluating on training set...")
    train_loss, train_accuracy = model.evaluate(x_train, y_train, verbose=0)
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Training Loss: {train_loss:.4f}")
    
    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    val_loss, val_accuracy = model.evaluate(x_val, y_val, verbose=0)
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    print(f"\n=== Summary ===")
    print(f"Model: {model_name}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

if __name__ == "__main__":
    evaluate_model_on_datasets()
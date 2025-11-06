#!/usr/bin/env python3
"""
Comprehensive test script to evaluate the trained model's performance
"""

import tensorflow as tf
import numpy as np
import os

def test_trained_model():
    """Test the trained model's ability to classify all CIFAR-10 classes"""
    print("Testing trained model for CIFAR-10 classification...")
    
    # CIFAR-10 class names
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Load CIFAR-10 dataset
    print("Loading CIFAR-10 dataset...")
    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()  # pyright: ignore[reportAttributeAccessIssue]
    
    # Normalize the test data
    x_test = x_test / 255.0
    
    # Try to load the trained model
    model = None
    model_name = None
    
    # Try to load the improved model first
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
    
    # If no trained model available, create a simple model for testing
    if model is None:
        print("No trained model found. Creating a simple test model...")
        model = tf.keras.Sequential([  # pyright: ignore[reportAttributeAccessIssue]
            tf.keras.layers.Flatten(input_shape=(32, 32, 3)),  # pyright: ignore[reportAttributeAccessIssue]
            tf.keras.layers.Dense(128, activation='relu'),  # pyright: ignore[reportAttributeAccessIssue]
            tf.keras.layers.Dense(10, activation='softmax')  # pyright: ignore[reportAttributeAccessIssue]
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model_name = "Simple Test Model"
        print("Test model created.")
    
    # Evaluate overall model performance
    print(f"\n=== Overall Model Evaluation ===")
    try:
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
    except Exception as e:
        print(f"Could not evaluate model performance: {e}")
    
    # Test classification for each class
    print(f"\n=== Per-Class Classification Test ===")
    correct_predictions = {i: 0 for i in range(10)}
    total_samples = {i: 0 for i in range(10)}
    
    # Test a sample of images from each class
    samples_per_class = 5
    for class_idx in range(10):
        class_indices = np.where(y_test == class_idx)[0]
        total_samples[class_idx] = len(class_indices)
        
        print(f"\nTesting {class_names[class_idx]} classification:")
        for i in range(min(samples_per_class, len(class_indices))):
            idx = class_indices[i]
            sample_image = x_test[idx]
            true_label = y_test[idx][0]
            
            # Make prediction
            sample_image_batch = np.expand_dims(sample_image, axis=0)
            predictions = model.predict(sample_image_batch, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = np.max(predictions[0])
            
            # Track correct predictions
            if predicted_class == true_label:
                correct_predictions[class_idx] += 1
            
            print(f"  Sample {i+1}: True={class_names[true_label]}, Predicted={class_names[predicted_class]}, Confidence={confidence:.2%}")
    
    # Calculate per-class accuracy
    print(f"\n=== Per-Class Accuracy ===")
    for class_idx in range(10):
        if total_samples[class_idx] > 0:
            accuracy = correct_predictions[class_idx] / min(samples_per_class, total_samples[class_idx])
            print(f"{class_names[class_idx]}: {accuracy:.2%} ({correct_predictions[class_idx]}/{min(samples_per_class, total_samples[class_idx])})")
    
    # Test dog and cat classification specifically (as in the original test)
    print(f"\n=== Dog and Cat Classification Focus ===")
    dog_indices = np.where(y_test == 5)[0]  # Dog class is index 5
    cat_indices = np.where(y_test == 3)[0]  # Cat class is index 3
    
    dog_correct = 0
    cat_correct = 0
    dog_tested = min(10, len(dog_indices))
    cat_tested = min(10, len(cat_indices))
    
    # Test dog classification
    print(f"\nTesting dog classification (first {dog_tested} samples):")
    for i in range(dog_tested):
        idx = dog_indices[i]
        sample_image = x_test[idx]
        true_label = y_test[idx][0]
        
        # Make prediction
        sample_image_batch = np.expand_dims(sample_image, axis=0)
        predictions = model.predict(sample_image_batch, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        if predicted_class == true_label:
            dog_correct += 1
        
        print(f"  Dog Sample {i+1}: Predicted={class_names[predicted_class]}, Confidence={confidence:.2%}")
    
    # Test cat classification
    print(f"\nTesting cat classification (first {cat_tested} samples):")
    for i in range(cat_tested):
        idx = cat_indices[i]
        sample_image = x_test[idx]
        true_label = y_test[idx][0]
        
        # Make prediction
        sample_image_batch = np.expand_dims(sample_image, axis=0)
        predictions = model.predict(sample_image_batch, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        if predicted_class == true_label:
            cat_correct += 1
        
        print(f"  Cat Sample {i+1}: Predicted={class_names[predicted_class]}, Confidence={confidence:.2%}")
    
    print(f"\nDog Classification Accuracy: {dog_correct/dog_tested:.2%} ({dog_correct}/{dog_tested})")
    print(f"Cat Classification Accuracy: {cat_correct/cat_tested:.2%} ({cat_correct}/{cat_tested})")
    
    if model_name is not None and "Simple Test Model" in model_name:
        print(f"\nNote: These results are using a {model_name}. For accurate results, please train the full model using image_classifier.py or transfer_learning_model.py")

def test_model_architecture():
    """Test that the model architecture is correct"""
    print("\n=== Model Architecture Test ===")
    
    # Try to load the trained model
    model = None
    
    # Try to load the improved model first
    if os.path.exists('image_classifier_model_improved.h5'):
        try:
            model = tf.keras.models.load_model('image_classifier_model_improved.h5')  # pyright: ignore[reportAttributeAccessIssue]
            print("Loaded Improved Model successfully!")
        except Exception as e:
            print(f"Failed to load improved model: {e}")
    
    # If improved model not available, try the original model
    if model is None and os.path.exists('image_classifier_model.h5'):
        try:
            model = tf.keras.models.load_model('image_classifier_model.h5')  # pyright: ignore[reportAttributeAccessIssue]
            print("Loaded Original Model successfully!")
        except Exception as e:
            print(f"Failed to load original model: {e}")
    
    if model is not None:
        print(f"Model Input Shape: {model.input_shape}")
        print(f"Model Output Shape: {model.output_shape}")
        print(f"Total Parameters: {model.count_params():,}")
        
        # Check that input shape is correct for CIFAR-10
        if model.input_shape == (None, 32, 32, 3):
            print("✓ Input shape is correct for CIFAR-10 images")
        else:
            print("✗ Input shape is incorrect for CIFAR-10 images")
            
        # Check that output shape is correct for CIFAR-10
        if model.output_shape == (None, 10):
            print("✓ Output shape is correct for CIFAR-10 classes")
        else:
            print("✗ Output shape is incorrect for CIFAR-10 classes")
    else:
        print("No trained model found to test architecture")

if __name__ == "__main__":
    test_trained_model()
    test_model_architecture()
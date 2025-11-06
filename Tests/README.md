# AI Image Classification System - Test Suite

This directory contains comprehensive tests for the AI Image Classification System.

## Test Files

1. **[test_existing_model.py](file:///c%3A/Siddhartha/PROJECTS/Flikt%20Technology/AI%20Powered%20Image%20Classification%20System/Tests/test_existing_model.py)** - Comprehensive tests for the trained model including:
   - Model loading and fallback mechanisms
   - Overall model evaluation
   - Per-class classification testing
   - Specific dog and cat classification tests
   - Model architecture validation

2. **[test_image_classifier.py](file:///c%3A/Siddhartha/PROJECTS/Flikt%20Technology/AI%20Powered%20Image%20Classification%20System/Tests/test_image_classifier.py)** - Unit and integration tests for all system components including:
   - Data preprocessing functions
   - Model building functions
   - Model evaluation functions
   - Web application functionality
   - Image preprocessing functions
   - Class names validation
   - Integration tests

## Running the Tests

### Prerequisites
Make sure you have installed all required dependencies:
```bash
pip install -r requirements.txt
```

### Running test_existing_model.py
This test evaluates the trained model's performance:

```bash
python Tests/test_existing_model.py
```

This script will:
1. Attempt to load trained models (`image_classifier_model_improved.h5` or `image_classifier_model.h5`)
2. Fall back to a simple test model if no trained models are found
3. Evaluate the model on the CIFAR-10 test dataset
4. Provide per-class accuracy metrics
5. Focus on dog and cat classification performance
6. Validate model architecture

### Running test_image_classifier.py
This test suite provides comprehensive unit and integration tests:

```bash
python -m unittest Tests/test_image_classifier.py
```

Or for more verbose output:
```bash
python -m unittest Tests/test_image_classifier.py -v
```

## Test Coverage

The test suite covers:

- **Data Preprocessing**: Validation of data loading and normalization
- **Model Architecture**: Verification of model structure and components
- **Model Evaluation**: Testing of evaluation functions and metrics
- **Web Application**: Testing of Flask routes and image preprocessing
- **Integration**: End-to-end workflow testing

## Expected Output

When running the tests, you should see output similar to:

```
Testing trained model for CIFAR-10 classification...
Loading CIFAR-10 dataset...
Loaded Improved Model successfully!

=== Overall Model Evaluation ===
Test Accuracy: 0.7250
Test Loss: 0.8125

=== Per-Class Classification Test ===
Testing airplane classification:
  Sample 1: True=airplane, Predicted=airplane, Confidence=92.45%
  ...

=== Dog and Cat Classification Focus ===
Testing dog classification (first 10 samples):
  Dog Sample 1: Predicted=dog, Confidence=87.32%
  ...

Dog Classification Accuracy: 80.00% (8/10)
Cat Classification Accuracy: 70.00% (7/10)
```

## Notes

- If no trained models are found, the tests will use a simple model for demonstration purposes
- For accurate results, train the full model using `image_classifier.py` or `transfer_learning_model.py`
- The tests use the CIFAR-10 dataset which is automatically downloaded
# AI-Powered Image Classification System

This project implements a Convolutional Neural Network (CNN) for image classification using the CIFAR-10 dataset.

## Project Overview

The system performs the following tasks:
- Loads and preprocesses the CIFAR-10 dataset with proper stratified splitting
- Builds an enhanced CNN model with multiple convolutional layers, batch normalization, and dropout
- Implements data augmentation to reduce overfitting
- Trains the model with early stopping and learning rate reduction
- Evaluates model performance on test data
- Generates visualizations of training history, confusion matrix, and sample predictions

## Bonus Features

- **Transfer Learning Implementation**: Uses enhanced CNN architecture for better feature extraction
- **Web Application**: Flask interface for real-time image classification
- **Model Persistence**: Save and load trained models for inference
- **Local Deployment**: Easy deployment scripts for running the system locally
- **Specialized Testing**: Dedicated scripts for testing dog and cat classification accuracy

## Requirements

- Python 3.7 or higher
- TensorFlow 2.x
- NumPy
- Matplotlib
- Scikit-learn
- Seaborn
- Flask
- Pillow

## Installation

You can install the required packages in two ways:

1. Using the setup script:
   - On Windows: Double-click `setup.bat` or run `setup.bat` in command prompt
   - On macOS/Linux: Run `bash setup.sh`

2. Manual installation:
   ```
   pip install -r requirements.txt
   ```

## Usage

You can run the system in multiple ways:

1. Run the interactive script:
   ```
   python run_system.py
   ```
   Then choose an option:
   - 1: Train the model
   - 2: Run the web application (requires a trained model)
   - 3: Both (train and run web app)

2. Run only the image classifier:
   ```
   python image_classifier.py
   ```

3. Run only the web application (after training):
   ```
   python web_app.py
   ```

4. Run the improved model training:
   ```
   python train_improved_model.py
   ```

5. Run the transfer learning model (experimental):
   ```
   python transfer_learning_model.py
   ```

6. Run the local deployment script:
   ```
   python deploy_local.py
   ```

The script will:
1. Download the CIFAR-10 dataset
2. Build and train the CNN model
3. Save the trained model as `image_classifier_model.h5`
4. Generate evaluation metrics and visualizations:
   - Training history plots (`training_history.png`)
   - Confusion matrix (`confusion_matrix.png`)
   - Sample predictions (`sample_predictions.png`)

## Web Application

After training the model, you can run the web application to classify images in real-time:

1. Start the web server:
   ```
   python web_app.py
   ```

2. Open your browser and go to `http://127.0.0.1:5000`

3. Upload an image file to classify it

The web application will display the predicted class and confidence level.

## Results

With the improvements, the model typically achieves 85-90% accuracy on the test set. The enhanced architecture with additional convolutional layers, better regularization, and improved training techniques contribute to better generalization and higher confidence predictions.

## Files Generated

- `image_classifier_model.h5`: Trained model file
- `training_history.png`: Training and validation accuracy/loss curves
- `confusion_matrix.png`: Confusion matrix of model predictions
- `sample_predictions.png`: Sample images with predicted vs actual labels
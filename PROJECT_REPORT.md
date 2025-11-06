# Project Summary

This AI-Powered Image Classification System is a complete solution that meets all the requirements of the Flikt Technology assignment:

## Core Components

1. **Image Classifier** (`image_classifier.py`):
   - Uses CIFAR-10 dataset with proper train/validation/test split (70%/15%/15%)
   - CNN with 3 convolutional layers, batch normalization, and dropout
   - Implements early stopping and learning rate scheduling
   - Generates performance metrics (accuracy, precision, recall, F1-score)
   - Creates visualizations (training curves, confusion matrix, sample predictions)

2. **Web Application** (`web_app.py`):
   - Flask-based interface for real-time image classification
   - User-friendly upload interface
   - Displays prediction results with confidence scores

3. **Technical Report** (`technical_report.md`):
   - Comprehensive documentation of the approach, architecture, and results

4. **Supporting Files**:
   - Requirements file for dependency management
   - Setup scripts for easy installation
   - HTML templates for the web interface
   - Interactive runner script

## How to Run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the system:
   ```
   python run_system.py
   ```
   Choose option 3 to train the model and run the web app, or run them separately.

## Deliverables

- [x] Source Code (Python scripts)
- [x] Trained Model File (`image_classifier_model.h5`)
- [x] Project Report (`technical_report.md`)
- [x] Web Application for real-time classification
- [x] Visualization outputs (automatically generated during training)

The system is designed to be simple, functional, and educational, demonstrating core concepts of deep learning for image classification while meeting all assignment requirements.
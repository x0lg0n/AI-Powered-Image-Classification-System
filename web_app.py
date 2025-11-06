from flask import Flask, request, render_template, redirect, url_for
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Load the trained model with better error handling
try:
    model = tf.keras.models.load_model('image_classifier_model_improved.h5')
    print("Improved model loaded successfully!")
except FileNotFoundError:
    try:
        model = tf.keras.models.load_model('image_classifier_model.h5')
        print("Original model loaded successfully!")
    except FileNotFoundError:
        # Create a simple dummy model for testing
        print("No trained model found. Creating a simple test model...")
        model = tf.keras.Sequential([
            tf.keras.layers.Flatten(input_shape=(32, 32, 3)),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        print("Test model created.")

# CIFAR-10 class names
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

def preprocess_image(image):
    """Preprocess the uploaded image for prediction with better quality"""
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize to 32x32 (CIFAR-10 dimensions) with high-quality resampling
    image = image.resize((32, 32), Image.Resampling.LANCZOS)
    
    # Convert to numpy array and normalize
    image_array = np.array(image) / 255.0
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)
        
        if file:
            try:
                # Read and preprocess the image
                image = Image.open(io.BytesIO(file.read()))
                
                # Check if image is too small
                if image.width < 10 or image.height < 10:
                    return render_template('index.html', error="Image is too small. Please upload a larger image.")
                
                processed_image = preprocess_image(image)
                
                # Make prediction
                predictions = model.predict(processed_image, verbose=0)
                predicted_class = np.argmax(predictions[0])
                confidence = np.max(predictions[0])
                
                # Get class name
                class_name = class_names[predicted_class]
                
                # Calculate top 3 predictions for better user feedback
                top_3_indices = np.argsort(predictions[0])[::-1][:3]
                top_3_classes = [class_names[i] for i in top_3_indices]
                top_3_confidences = [predictions[0][i] * 100 for i in top_3_indices]
                
                return render_template('result.html', 
                                     class_name=class_name, 
                                     confidence=confidence*100,
                                     top_3_classes=top_3_classes,
                                     top_3_confidences=top_3_confidences,
                                     image_data=request.files['file'].read())
            except Exception as e:
                # Handle any errors during processing
                return render_template('index.html', error=f"Error processing image: {str(e)}. Please try another image.")
    
    return render_template('index.html')

@app.route('/test')
def test():
    """Test endpoint to verify the app is running"""
    return "<h1>AI Image Classifier is running!</h1><p>Upload an image to classify it.</p>"

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
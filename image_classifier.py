import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

# Load and preprocess the CIFAR-10 dataset
def load_and_preprocess_data():
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()  # pyright: ignore[reportAttributeAccessIssue]
    
    # Normalize pixel values to be between 0 and 1
    x_train, x_test = x_train / 255.0, x_test / 255.0
    
    # Split training data into training and validation sets
    # Using 70% for training, 15% for validation, 15% for testing
    # Fix: Use random splitting for better distribution
    from sklearn.model_selection import train_test_split
    
    # Split original training data: 85% for training, 15% for validation
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    
    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")
    print(f"Test samples: {len(x_test)}")
    
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)

# Build the CNN model with Transfer Learning
def build_model():
    print("Building Transfer Learning model with MobileNetV2...")
    
    # Load pre-trained MobileNetV2 without top layers
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(32, 32, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model
    base_model.trainable = False
    
    # Add custom top layers for CIFAR-10 classification
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(10, activation='softmax')  # 10 classes in CIFAR-10
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Train the model
def train_model(model, train_data, val_data):
    print("Training the model...")
    (x_train, y_train) = train_data
    (x_val, y_val) = val_data
    
    # Data augmentation
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    datagen.fit(x_train)
    
    # Early stopping to prevent overfitting
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Learning rate reduction
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=0.0001
    )
    
    # Train the model with data augmentation
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=32),
        steps_per_epoch=len(x_train) // 32,
        epochs=100,
        validation_data=(x_val, y_val),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return history

# Evaluate the model
def evaluate_model(model, test_data):
    print("Evaluating the model...")
    (x_test, y_test) = test_data
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Predictions
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = y_test.flatten()
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_classes))
    
    return y_true, y_pred_classes

# Visualize results
def visualize_results(history, y_true, y_pred_classes):
    print("Generating visualizations...")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png')
    plt.show()

# Show sample predictions
def show_sample_predictions(model, test_data):
    (x_test, y_test) = test_data
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Make predictions on a few test samples
    predictions = model.predict(x_test[:10])
    
    plt.figure(figsize=(15, 6))
    for i in range(10):
        plt.subplot(2, 5, i+1)
        plt.imshow(x_test[i])
        predicted_class = np.argmax(predictions[i])
        actual_class = y_test[i][0]
        plt.title(f"Predicted: {class_names[predicted_class]}\nActual: {class_names[actual_class]}")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('sample_predictions.png')
    plt.show()

# Main function
def main():
    print("Starting AI-Powered Image Classification System")
    
    # Load and preprocess data
    train_data, val_data, test_data = load_and_preprocess_data()
    
    # Build model
    model = build_model()
    print(model.summary())
    
    # Train model
    history = train_model(model, train_data, val_data)
    
    # Save model
    model.save('image_classifier_model.h5')
    print("Model saved as 'image_classifier_model.h5'")
    
    # Evaluate model
    y_true, y_pred_classes = evaluate_model(model, test_data)
    
    # Visualize results
    visualize_results(history, y_true, y_pred_classes)
    
    # Show sample predictions
    show_sample_predictions(model, test_data)
    
    print("Image classification system completed successfully!")

if __name__ == "__main__":
    main()
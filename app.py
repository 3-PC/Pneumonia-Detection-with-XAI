import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from flask import Flask, render_template, request, jsonify, send_from_directory
import cv2
from PIL import Image
import io
import base64
import json
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Global variable to store the loaded model
model = None

def load_model():
    """Load the trained CNN model"""
    global model
    try:
        model = keras.models.load_model('pneumonia_classifier_cnn.h5')
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def preprocess_image(image):
    """Preprocess the uploaded image for prediction"""
    # Convert PIL image to numpy array
    img_array = np.array(image)

    # Convert to RGB if it's grayscale
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)

    # Resize to 224x224 (standard for VGG16)
    img_array = cv2.resize(img_array, (224, 224))

    # Normalize pixel values to [0, 1]
    img_array = img_array.astype(np.float32) / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    print("----------------Received prediction request------------------")
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400

        # Read and preprocess image
        image = Image.open(file.stream)
        img_array = preprocess_image(image)

        # Make prediction
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500

        prediction = model.predict(img_array)
        confidence = float(prediction[0][0])

        # Determine result
        if confidence > 0.5:
            result = "Pneumonia Detected"
            confidence_percent = confidence * 100
        else:
            result = "Normal"
            confidence_percent = (1 - confidence) * 100

        return jsonify({
            'result': result,
            'confidence': confidence_percent,
            'heatmap': None,
            'heatmap_standalone': None
        })

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check if pneumonia_classifier_cnn.h5 exists.")

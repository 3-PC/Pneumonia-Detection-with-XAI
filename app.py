import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from flask import Flask, render_template, request, jsonify, send_from_directory
import cv2
from PIL import Image
import io
import base64
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tensorflow.keras.applications.vgg16 import preprocess_input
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

def generate_gradcam_heatmap(model, img_array, class_index=None):
    """Generate Grad-CAM heatmap for explainable AI"""
    try:
        # Get the last convolutional layer by finding the last Conv2D layer
        last_conv_layer = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer
        
        if last_conv_layer is None:
            print("No convolutional layer found for Grad-CAM")
            return None
        
        # Create a model that maps the input to the last conv layer and final prediction
        grad_model = keras.Model(
            inputs=model.inputs,
            outputs=[last_conv_layer.output, model.output]
        )
        
        # Compute gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            if class_index is None:
                class_index = tf.argmax(predictions[0])
            class_channel = predictions[:, class_index]
        
        # Compute gradients
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Multiply each channel in the feature map array by its importance
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        return None

def create_heatmap_visualization(original_img, heatmap, alpha=0.4):
    """Create visualization combining original image with heatmap"""
    # Resize heatmap to match original image
    heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    # Convert heatmap to RGB
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Overlay heatmap on original image
    superimposed_img = heatmap * alpha + original_img * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return superimposed_img

# @app.route('/')
# def index():
#     """Main page"""
#     return render_template('index.html')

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
        
        # Generate Grad-CAM heatmap
        heatmap = generate_gradcam_heatmap(model, img_array)
        
        if heatmap is not None:
            # Convert original image for overlay
            original_img = np.array(image)
            if len(original_img.shape) == 2:
                original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
            elif original_img.shape[2] == 4:
                original_img = cv2.cvtColor(original_img, cv2.COLOR_RGBA2RGB)
            
            # Create heatmap visualization
            heatmap_viz = create_heatmap_visualization(original_img, heatmap)
            
            # Convert to base64 for web display
            heatmap_pil = Image.fromarray(heatmap_viz)
            buffer = io.BytesIO()
            heatmap_pil.save(buffer, format='PNG')
            heatmap_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            # Also create a standalone heatmap
            heatmap_standalone = np.uint8(255 * heatmap)
            heatmap_standalone = cv2.applyColorMap(heatmap_standalone, cv2.COLORMAP_JET)
            heatmap_standalone = cv2.resize(heatmap_standalone, (original_img.shape[1], original_img.shape[0]))
            heatmap_pil_standalone = Image.fromarray(heatmap_standalone)
            buffer_standalone = io.BytesIO()
            heatmap_pil_standalone.save(buffer_standalone, format='PNG')
            heatmap_standalone_b64 = base64.b64encode(buffer_standalone.getvalue()).decode()
        else:
            heatmap_b64 = None
            heatmap_standalone_b64 = None
        
        return jsonify({
            'result': result,
            'confidence': confidence_percent,
            'heatmap': heatmap_b64,
            'heatmap_standalone': heatmap_standalone_b64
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

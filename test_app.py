#!/usr/bin/env python3
"""
Simple test script for the pneumonia detection web application
"""

import requests
import json
import os
from PIL import Image
import numpy as np

def create_test_image():
    """Create a simple test image for testing"""
    # Create a simple 224x224 RGB image
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    img.save('test_image.png')
    return 'test_image.png'

def test_health_endpoint():
    """Test the health endpoint"""
    try:
        response = requests.get('http://localhost:5000/health')
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Health check passed: {data}")
            return True
        else:
            print(f"✗ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to server. Make sure the app is running.")
        return False

def test_prediction_endpoint():
    """Test the prediction endpoint with a test image"""
    try:
        # Create test image
        test_image_path = create_test_image()
        
        # Test prediction
        with open(test_image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post('http://localhost:5000/predict', files=files)
        
        # Clean up test image
        os.remove(test_image_path)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Prediction test passed:")
            print(f"  - Result: {data.get('result', 'N/A')}")
            print(f"  - Confidence: {data.get('confidence', 'N/A')}%")
            print(f"  - Has heatmap: {data.get('heatmap') is not None}")
            return True
        else:
            print(f"✗ Prediction test failed: {response.status_code}")
            print(f"  Response: {response.text}")
            return False
    except Exception as e:
        print(f"✗ Prediction test error: {e}")
        return False

def main():
    """Run all tests"""
    print("Testing Pneumonia Detection Web Application")
    print("=" * 50)
    
    # Test health endpoint
    health_ok = test_health_endpoint()
    
    if health_ok:
        # Test prediction endpoint
        prediction_ok = test_prediction_endpoint()
        
        if prediction_ok:
            print("\n✓ All tests passed! The application is working correctly.")
        else:
            print("\n✗ Prediction test failed. Check the model file and dependencies.")
    else:
        print("\n✗ Health check failed. Make sure the Flask app is running.")
        print("  Run: python app.py")

if __name__ == "__main__":
    main()




# Pneumonia Detection with XAI

A web application for pneumonia detection from chest X-rays, using a CNN and Grad-CAM explainability visualizations.

## Features

- **AI-Powered Detection**: Uses a trained CNN model to detect pneumonia in chest X-ray images
- **Explainable AI**: Provides Grad-CAM heatmaps showing which areas of the image influenced the AI's decision
- **Modern UI**: Responsive web interface with drag-and-drop upload (Flask templates and a React frontend)
- **Real-time Analysis**: Instant predictions with confidence scores
- **Multiple Visualizations**: Original image, heatmap, and overlay views

## Installation

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Model File**: Make sure `pneumonia_classifier_cnn.h5` is in the project directory

3. **(Optional) React Frontend**:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## Usage

1. **Start the Application**:
   ```bash
   python app.py
   ```

2. **Access the Web Interface**:
   - Flask UI: open `http://localhost:5000` if the template route is enabled
   - React UI: start the frontend and point it at the Flask `/predict` API
   - Upload a chest X-ray image (JPG, PNG, or DICOM format)
   - View the prediction and Grad-CAM heatmaps

## How It Works

1. **Image Upload**: Users can drag and drop or click to upload chest X-ray images
2. **Preprocessing**: Images are automatically resized and normalized for the CNN model
3. **Prediction**: The trained CNN model analyzes the image and provides a confidence score
4. **Explainable AI**: Grad-CAM generates heatmaps showing important regions
5. **Visualization**: Results are displayed with original image, heatmap, and overlay views

## Technical Details

- **Framework**: Flask web application (API) with optional React/Vite frontend
- **AI Model**: Convolutional Neural Network (CNN) for pneumonia detection
- **Explainable AI**: Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Image Processing**: OpenCV and PIL for image manipulation
- **Visualization**: Matplotlib / OpenCV for heatmap generation

## File Structure

```
├── app.py                              # Flask API (prediction + Grad-CAM)
├── Untitled.ipynb                      # Training, evaluation, and Grad-CAM notebook
├── templates/
│   └── index.html                      # Flask web interface template
├── static/
│   ├── script.js                       # Flask UI client logic
│   └── style.css                       # Flask UI styles
├── frontend/                           # React (Vite) frontend
├── test_app.py                         # API smoke tests
├── requirements.txt                    # Python dependencies
├── project review 1 sem 5 codebase.pdf # Project review document
└── README.md                           # This file
```

## API Endpoints

- `POST /predict`: Image prediction endpoint (returns result, confidence, heatmaps)
- `GET /health`: Health check endpoint

## Requirements

- Python 3.8+
- TensorFlow 2.16+
- Flask 2.3+
- OpenCV 4.8+
- Pillow 10.0+

## Troubleshooting

1. **Model Loading Issues**: Ensure `pneumonia_classifier_cnn.h5` exists and is accessible
2. **Memory Issues**: Large images may require more RAM; consider resizing before upload
3. **Dependencies**: Make sure all packages in `requirements.txt` are installed correctly

## Security Note

This application is designed for educational and research purposes. For production use, consider adding:
- Input validation and sanitization
- Rate limiting
- Authentication and authorization
- HTTPS encryption
- Error logging and monitoring

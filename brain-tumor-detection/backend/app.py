"""
Brain Tumor Detection Flask API
REST API for brain tumor classification with CNN
"""

import os
import logging
from datetime import datetime
import numpy as np
import imghdr
from werkzeug.utils import secure_filename
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from flask import Flask, request, jsonify
from flask_cors import CORS

# Configuration
MODEL_PATH = '../models/brain_tumor_model.h5'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
MAX_IMAGE_DIMENSION = 2000
IMG_SIZE = 150

# Initialize Flask app
app = Flask(__name__)
CORS(app, origins=['http://localhost:8000', 'http://127.0.0.1:8000'])
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instance (lazy loading)
model = None


def load_model():
    """
    Lazy load the model on first request.
    Uses singleton pattern with global variable.
    """
    global model
    
    if model is None:
        logger.info("Loading model for the first time...")
        
        if not os.path.exists(MODEL_PATH):
            logger.error(f"Model file not found at {MODEL_PATH}")
            raise FileNotFoundError(
                f"Model not found. Please train the model first by running: python train.py"
            )
        
        try:
            model = keras.models.load_model(MODEL_PATH, compile=False)
            model.make_predict_function()  # Initialize graph for thread safety
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    return model


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image_file(file):
    """
    Comprehensive file validation:
    - Extension check
    - Magic number verification
    - Dimension check
    """
    # Check filename
    if not file or file.filename == '':
        return False, "No file provided"
    
    # Extension check
    if not allowed_file(file.filename):
        return False, f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
    
    # Read file into memory
    file_data = file.read()
    file.seek(0)  # Reset file pointer
    
    # Size check
    if len(file_data) > MAX_FILE_SIZE:
        return False, f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
    
    # Magic number check (prevent extension spoofing)
    file.seek(0)
    image_type = imghdr.what(file)
    file.seek(0)
    
    if image_type not in ['png', 'jpeg']:
        return False, "Invalid image format. File may be corrupted or not a real image."
    
    # Try to open with PIL
    try:
        img = Image.open(file)
        
        # Dimension check
        if img.size[0] > MAX_IMAGE_DIMENSION or img.size[1] > MAX_IMAGE_DIMENSION:
            return False, f"Image dimensions too large. Maximum: {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}px"
        
        # Verify it's a valid image by loading pixel data
        img.verify()
        
        # Re-open after verify (verify closes the file)
        file.seek(0)
        img = Image.open(file)
        
        return True, img
        
    except Exception as e:
        logger.warning(f"Image validation error: {str(e)}")
        return False, f"Invalid or corrupted image file"


def preprocess_image(img):
    """
    Preprocess image for model prediction:
    - Resize to 150x150
    - Convert to RGB
    - Normalize to [0, 1]
    - Expand dimensions for batch
    """
    # Convert to RGB (handles grayscale and RGBA)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    
    # Convert to array
    img_array = np.array(img)
    
    # Normalize to [0, 1]
    img_array = img_array.astype('float32') / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    model_loaded = model is not None
    
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'model_loaded': model_loaded
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint.
    Accepts image file and returns tumor detection results.
    """
    try:
        # Check if file is in request
        if 'file' not in request.files:
            logger.warning("No file in request")
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Validate file
        is_valid, result = validate_image_file(file)
        
        if not is_valid:
            logger.warning(f"Validation failed: {result}")
            return jsonify({'error': result}), 400
        
        # At this point, result is the PIL Image
        img = result
        logger.info(f"Processing image: {secure_filename(file.filename)}")
        
        # Preprocess image
        img_array = preprocess_image(img)
        
        # Load model (lazy loading)
        clf_model = load_model()
        
        # Make prediction
        prediction = clf_model.predict(img_array, verbose=0)[0][0]
        
        # Interpret results
        has_tumor = bool(prediction >= 0.5)
        confidence = float(max(prediction, 1 - prediction) * 100)
        
        # Generate diagnosis message
        if has_tumor:
            diagnosis = "Brain Tumor Detected"
            if confidence < 60:
                diagnosis += " (Low Confidence)"
        else:
            diagnosis = "No Tumor Detected"
            if confidence < 60:
                diagnosis += " (Low Confidence)"
        
        # Warning for uncertain predictions
        warning = None
        if confidence < 60:
            warning = "The model has low confidence in this prediction. Please consult a medical professional."
        
        # Prepare response
        response = {
            'has_tumor': has_tumor,
            'confidence': round(confidence, 2),
            'diagnosis': diagnosis,
            'raw_prediction': round(float(prediction), 4),
            'timestamp': datetime.utcnow().isoformat()
        }
        
        if warning:
            response['warning'] = warning
        
        logger.info(f"Prediction: {diagnosis} (Confidence: {confidence:.2f}%)")
        
        return jsonify(response), 200
        
    except FileNotFoundError as e:
        logger.error(f"Model not found: {str(e)}")
        return jsonify({
            'error': 'Model not available. Please train the model first.'
        }), 503
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'An error occurred during prediction. Please try again.'
        }), 500


@app.route('/api/train', methods=['POST'])
def train():
    """
    Placeholder endpoint for training.
    In production, this would trigger model retraining.
    """
    return jsonify({
        'message': 'Training endpoint placeholder',
        'instructions': 'To train the model, run: python train.py'
    }), 200


# Error handlers
@app.errorhandler(400)
def bad_request(error):
    """Handle bad request errors."""
    return jsonify({'error': 'Bad request'}), 400


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large errors."""
    return jsonify({
        'error': f'File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB'
    }), 413


@app.errorhandler(500)
def internal_server_error(error):
    """Handle internal server errors."""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'error': 'Internal server error'}), 500


@app.errorhandler(503)
def service_unavailable(error):
    """Handle service unavailable errors."""
    return jsonify({'error': 'Service temporarily unavailable'}), 503


if __name__ == '__main__':
    logger.info("Starting Brain Tumor Detection API...")
    logger.info(f"Model path: {MODEL_PATH}")
    logger.info(f"Allowed file types: {ALLOWED_EXTENSIONS}")
    logger.info(f"Max file size: {MAX_FILE_SIZE // (1024*1024)}MB")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

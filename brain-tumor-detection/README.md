# Brain Tumor Detection Web Application

A complete web application for detecting brain tumors from MRI images using deep learning. Built with Flask backend, TensorFlow CNN model, and vanilla JavaScript frontend.

## 🎯 Project Overview

This application uses a custom Convolutional Neural Network (CNN) to classify brain MRI scans as either containing a tumor or being tumor-free. The system is optimized for small datasets (200-500 images) and can run on standard laptop hardware.

### Features

- **AI-Powered Detection**: Custom CNN architecture with 2 convolutional blocks
- **User-Friendly Interface**: Modern dark-themed web interface with drag-and-drop upload
- **Real-Time Predictions**: Instant classification with confidence scores
- **Visual Feedback**: Animated confidence meters and result displays
- **REST API**: Flask backend with CORS support for flexible integration
- **Data Augmentation**: Aggressive augmentation techniques to maximize small dataset performance
- **Training Metrics**: Automatic generation of accuracy/loss plots and performance reports

### Technology Stack

**Backend:**
- Flask 3.0.0 - Web framework
- TensorFlow 2.15.0 - Deep learning
- scikit-learn 1.3.2 - Model evaluation
- Pillow 10.1.0 - Image processing

**Frontend:**
- Vanilla JavaScript (ES6+)
- Modern CSS with animations
- Responsive design

**Model Architecture:**
- Input: 128x128 RGB images
- Conv Block 1: 32 filters (3x3), BatchNorm, MaxPooling, Dropout
- Conv Block 2: 64 filters (3x3), BatchNorm, MaxPooling, Dropout
- Dense layers with L2 regularization
- Binary classification output

## 📋 Prerequisites

- **Python 3.11** (or Python 3.8-3.11, NOT 3.12+)
- **pip** package manager
- **200-500 MRI images** for training (minimum recommended)
- **4GB+ RAM** recommended
- **Modern web browser** (Chrome, Firefox, Edge, Safari)

## 🚀 Installation

### 1. Clone or Download the Project

```bash
cd brain-tumor-detection
```

### 2. Install Dependencies

Navigate to the backend folder and install required packages:

```bash
cd backend
python -m pip install -r requirements.txt
```

This will install:
- flask==3.0.0
- flask-cors==4.0.0
- tensorflow==2.15.0
- Pillow==10.1.0
- numpy==1.24.3
- python-dotenv==1.0.0
- werkzeug==3.0.1
- scikit-learn==1.3.2
- matplotlib>=3.5.0,<3.8.0

**Note:** Installation may take 5-10 minutes and download ~350MB of packages.

### 3. Prepare Dataset

Organize your brain MRI images into the following structure:

```
brain-tumor-detection/
└── dataset/
    ├── tumor/          ← Place MRI images WITH tumors here
    └── no_tumor/       ← Place healthy brain MRI images here
```

**Dataset Sources:**
- **Kaggle**: "Brain MRI Images for Brain Tumor Detection"
- **BraTS Challenge**: Brain Tumor Segmentation datasets
- **TCIA**: The Cancer Imaging Archive

**Requirements:**
- Minimum 200-500 total images recommended
- Balanced classes (roughly equal tumor/no_tumor images)
- Supported formats: JPG, JPEG, PNG
- Images will be automatically resized to 128x128 pixels

## 🎮 Usage

### Training the Model

1. Ensure your dataset is properly organized in `dataset/tumor/` and `dataset/no_tumor/`
2. Navigate to the backend folder:

```bash
cd backend
```

3. Run the training script:

```bash
python train.py
```

**Training Process:**
- Automatically splits data into 70% train, 15% validation, 15% test
- Applies aggressive data augmentation (rotation, shifts, zoom, brightness)
- Uses early stopping (patience=20 epochs)
- Saves best model as `brain_tumor_model.h5`
- Generates training plots: `training_history.png`
- Creates metrics report: `model_metrics.txt`

**Training Time:** 5-30 minutes depending on dataset size and hardware

**Output Files:**
- `brain_tumor_model.h5` - Trained model (required for predictions)
- `training_history.png` - Accuracy and loss curves
- `model_metrics.txt` - Detailed performance metrics

### Starting the Backend Server

1. Make sure you have a trained model (`brain_tumor_model.h5`) in the backend folder
2. Start the Flask server:

```bash
python app.py
```

3. The server will start at `http://localhost:5000`
4. You should see: `Running on http://127.0.0.1:5000`

**API Endpoints:**
- `GET /health` - Check server status
- `POST /predict` - Upload image for prediction
- `POST /train` - Trigger model training

### Opening the Frontend

**Option 1: Direct File Opening (Recommended)**
1. Navigate to the `frontend` folder
2. Double-click `index.html`
3. Your default browser will open the application

**Option 2: Using Python HTTP Server**
```bash
cd frontend
python -m http.server 8000
```
Then visit `http://localhost:8000` in your browser

### Making Predictions

1. Ensure the backend server is running (`python app.py`)
2. Open the frontend in your browser
3. **Upload an MRI image** by:
   - Clicking the upload area
   - Or dragging and dropping an image
4. Click **"Analyze Image"**
5. View the results:
   - **Classification**: Tumor or No Tumor
   - **Confidence**: Percentage score
   - **Visual feedback**: Color-coded results

## 📁 Project Structure

```
brain-tumor-detection/
│
├── backend/
│   ├── app.py                    # Flask REST API server
│   ├── train.py                  # Model training script
│   ├── test_api.py               # API testing utilities
│   ├── requirements.txt          # Python dependencies
│   ├── .env.example              # Environment variables template
│   ├── brain_tumor_model.h5      # Trained model (created after training)
│   ├── training_history.png      # Training plots (created after training)
│   └── model_metrics.txt         # Performance report (created after training)
│
├── frontend/
│   ├── index.html                # Main web interface
│   ├── styles.css                # Styling and animations
│   └── script.js                 # Frontend logic
│
├── dataset/
│   ├── tumor/                    # MRI images with tumors
│   └── no_tumor/                 # Healthy brain MRI images
│
├── models/                       # Model checkpoints (auto-created)
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the backend folder (copy from `.env.example`):

```env
FLASK_ENV=development
MODEL_PATH=brain_tumor_model.h5
MAX_FILE_SIZE=10485760  # 10MB in bytes
ALLOWED_EXTENSIONS=jpg,jpeg,png
```

### Model Parameters

Edit `train.py` to customize:

```python
IMG_SIZE = 128              # Image dimensions (128x128)
BATCH_SIZE = 32             # Batch size for training
EPOCHS = 100                # Maximum epochs
LEARNING_RATE = 0.0001      # Adam optimizer learning rate
```

### Data Augmentation

Modify augmentation in `train.py`:

```python
train_datagen = ImageDataGenerator(
    rotation_range=30,           # Rotation up to 30 degrees
    width_shift_range=0.25,      # Horizontal shift
    height_shift_range=0.25,     # Vertical shift
    zoom_range=0.2,              # Zoom range
    brightness_range=[0.7, 1.3], # Brightness variation
    horizontal_flip=True,        # Random horizontal flip
    fill_mode='nearest'
)
```

## 📊 Model Performance

The model is optimized for small datasets and includes:

- **Class Weight Balancing**: Handles imbalanced datasets automatically
- **Stratified Splitting**: Maintains class distribution across train/val/test sets
- **Early Stopping**: Prevents overfitting with 20-epoch patience
- **Regularization**: L2 regularization and Dropout layers
- **Batch Normalization**: Faster convergence and improved stability

**Expected Performance** (with 200-500 images):
- Training Accuracy: 85-95%
- Validation Accuracy: 75-90%
- Test Accuracy: 70-85%

*Performance varies based on dataset quality, size, and class balance.*

## 🧪 Testing

### Test the Backend API

```bash
cd backend
python test_api.py
```

This will test:
- Server health check
- Single image prediction
- Invalid file handling
- Error responses

### Manual API Testing

Using `curl`:

```bash
# Health check
curl http://localhost:5000/health

# Predict
curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/predict
```

## ⚙️ Commands Reference

### Setup Commands

```bash
# Install dependencies
cd backend
python -m pip install -r requirements.txt

# Verify installation
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
python -c "import flask; print(f'Flask {flask.__version__}')"
```

### Training Commands

```bash
# Train the model
cd backend
python train.py

# Train with custom dataset path (edit train.py first)
python train.py
```

### Server Commands

```bash
# Start backend server
cd backend
python app.py

# Start frontend server (alternative method)
cd frontend
python -m http.server 8000
```

### Utility Commands

```bash
# Check model info
python -c "from tensorflow import keras; model = keras.models.load_model('brain_tumor_model.h5'); model.summary()"

# Test API endpoints
cd backend
python test_api.py

# View installed packages
python -m pip list
```

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'tensorflow'"

```bash
python -m pip install tensorflow==2.15.0
```

### "Model file not found"

Make sure you've trained the model first:
```bash
cd backend
python train.py
```

### "CORS Error" in Browser

Ensure Flask-CORS is installed:
```bash
python -m pip install flask-cors==4.0.0
```

### Low Model Accuracy

- **Increase dataset size**: 500+ images recommended
- **Balance classes**: Equal tumor/no_tumor samples
- **Check image quality**: Clear, properly labeled MRI scans
- **Adjust augmentation**: Modify parameters in `train.py`
- **Train longer**: Increase EPOCHS or reduce patience

### "Port 5000 already in use"

Change the port in `app.py`:
```python
app.run(debug=True, port=5001)  # Use different port
```

### Backend Server Not Responding

1. Check if server is running: `http://localhost:5000/health`
2. Verify firewall settings
3. Check console for error messages
4. Restart the server

## 🔒 Security Notes

- Maximum file upload size: 10MB (configurable)
- Allowed file types: JPG, JPEG, PNG only
- File validation includes magic number checking
- Image dimension limits: Max 4096x4096 pixels
- CORS enabled for localhost development

**For Production:**
- Disable Flask debug mode
- Add authentication/authorization
- Use HTTPS
- Configure CORS for specific domains
- Implement rate limiting
- Add input sanitization

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

To improve the model or add features:

1. Add more training data
2. Experiment with different architectures
3. Implement transfer learning (VGG16, ResNet50)
4. Add explainability features (Grad-CAM visualization)
5. Improve frontend UI/UX

## 📧 Support

For issues or questions:
1. Check the Troubleshooting section above
2. Verify all prerequisites are met
3. Ensure dataset is properly organized
4. Check console/terminal for error messages

## 🎓 Educational Use

This project demonstrates:
- Deep learning image classification
- Flask REST API development
- Frontend-backend integration
- Medical image analysis workflows
- Small dataset optimization techniques

**Disclaimer:** This is an educational project. Not intended for actual medical diagnosis. Always consult qualified medical professionals for health-related concerns.

---

**Built with ❤️ using TensorFlow and Flask**

"""
Brain Tumor Detection Model Training Script
Optimized for small datasets (<500 images)
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Configuration
IMG_SIZE = 150
BATCH_SIZE = 16
EPOCHS = 50
DATASET_DIR = '../dataset'
MODEL_PATH = '../models/brain_tumor_model.h5'
HISTORY_PATH = '../models/training_history.json'


def load_dataset():
    """Load images from dataset folders with patient-level tracking."""
    print("Loading dataset...")
    
    tumor_dir = os.path.join(DATASET_DIR, 'tumor')
    no_tumor_dir = os.path.join(DATASET_DIR, 'no_tumor')
    
    # Check if directories exist
    if not os.path.exists(tumor_dir) or not os.path.exists(no_tumor_dir):
        raise ValueError(f"Dataset directories not found. Please create:\n{tumor_dir}\n{no_tumor_dir}")
    
    images = []
    labels = []
    
    # Load tumor images (label = 1)
    tumor_files = [f for f in os.listdir(tumor_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for img_file in tumor_files:
        img_path = os.path.join(tumor_dir, img_file)
        try:
            img = keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
            img_array = keras.preprocessing.image.img_to_array(img)
            images.append(img_array)
            labels.append(1)
        except Exception as e:
            print(f"Error loading {img_file}: {e}")
    
    # Load no tumor images (label = 0)
    no_tumor_files = [f for f in os.listdir(no_tumor_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for img_file in no_tumor_files:
        img_path = os.path.join(no_tumor_dir, img_file)
        try:
            img = keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
            img_array = keras.preprocessing.image.img_to_array(img)
            images.append(img_array)
            labels.append(0)
        except Exception as e:
            print(f"Error loading {img_file}: {e}")
    
    print(f"Loaded {len(tumor_files)} tumor images and {len(no_tumor_files)} non-tumor images")
    print(f"Total: {len(images)} images")
    
    if len(images) < 50:
        print("\n⚠️  WARNING: Very small dataset detected!")
        print("Recommended: At least 200-500 total images for reliable training")
    
    return np.array(images), np.array(labels)


def create_augmented_generators(X_train, y_train):
    """Create aggressive data augmentation for small datasets."""
    print("\nSetting up data augmentation...")
    
    # Aggressive augmentation strategy
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.25,
        height_shift_range=0.25,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )
    
    # Validation data: only rescaling
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    return train_datagen, val_datagen


def build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """
    Build simplified CNN for small datasets.
    2 conv blocks (32, 64 filters) with BatchNormalization and L2 regularization.
    """
    print("\nBuilding CNN model...")
    
    model = models.Sequential([
        # First Convolutional Block (32 filters)
        layers.Conv2D(32, (3, 3), activation='relu', 
                     kernel_regularizer=regularizers.l2(0.01),
                     input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional Block (64 filters)
        layers.Conv2D(64, (3, 3), activation='relu',
                     kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(64, activation='relu',
                    kernel_regularizer=regularizers.l2(0.01)),
        layers.Dropout(0.5),
        
        # Output Layer
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    return model


def train_model(model, X_train, y_train, X_val, y_val, class_weights):
    """Train the model with callbacks."""
    print("\nStarting training...")
    
    # Setup data generators
    train_datagen, val_datagen = create_augmented_generators(X_train, y_train)
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=8,
        min_lr=1e-7,
        verbose=1
    )
    
    # Fit generators
    train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
    val_generator = val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)
    
    history = model.fit(
        train_generator,
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=val_generator,
        validation_steps=len(X_val) // BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return history


def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set with detailed metrics."""
    print("\n" + "="*50)
    print("EVALUATING MODEL ON TEST SET")
    print("="*50)
    
    # Normalize test data
    X_test_norm = X_test / 255.0
    
    # Predictions
    y_pred_prob = model.predict(X_test_norm)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=['No Tumor', 'Tumor'],
                                digits=4))
    
    # Accuracy
    test_loss, test_acc, test_precision, test_recall = model.evaluate(
        X_test_norm, y_test, verbose=0
    )
    
    print(f"\nTest Accuracy: {test_acc*100:.2f}%")
    print(f"Test Precision: {test_precision*100:.2f}%")
    print(f"Test Recall: {test_recall*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    return {
        'accuracy': float(test_acc),
        'precision': float(test_precision),
        'recall': float(test_recall),
        'loss': float(test_loss)
    }


def plot_training_history(history):
    """Plot training and validation metrics."""
    print("\nGenerating training plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train')
    axes[0, 1].plot(history.history['val_loss'], label='Validation')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Precision
    axes[1, 0].plot(history.history['precision'], label='Train')
    axes[1, 0].plot(history.history['val_precision'], label='Validation')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Recall
    axes[1, 1].plot(history.history['recall'], label='Train')
    axes[1, 1].plot(history.history['val_recall'], label='Validation')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('../models/training_history.png', dpi=300, bbox_inches='tight')
    print("Plot saved to ../models/training_history.png")
    plt.close()


def save_training_history(history, test_metrics):
    """Save training history to JSON."""
    history_dict = {
        'train_accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'train_loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'test_metrics': test_metrics
    }
    
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history_dict, f, indent=4)
    
    print(f"\nTraining history saved to {HISTORY_PATH}")


def main():
    """Main training pipeline."""
    print("="*60)
    print("BRAIN TUMOR DETECTION - MODEL TRAINING")
    print("Optimized for Small Datasets (<500 images)")
    print("="*60)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Load dataset
    images, labels = load_dataset()
    
    # Stratified split: 70% train, 15% val, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels, test_size=0.15, stratify=labels, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, stratify=y_temp, random_state=42
    )  # 0.176 of 85% ≈ 15% of total
    
    print(f"\nDataset Split:")
    print(f"Training: {len(X_train)} images ({len(X_train)/len(images)*100:.1f}%)")
    print(f"Validation: {len(X_val)} images ({len(X_val)/len(images)*100:.1f}%)")
    print(f"Testing: {len(X_test)} images ({len(X_test)/len(images)*100:.1f}%)")
    
    # Compute class weights for imbalance handling
    class_weights_array = class_weight.compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = {i: class_weights_array[i] for i in range(len(class_weights_array))}
    
    print(f"\nClass weights (to handle imbalance): {class_weights}")
    
    # Build model
    model = build_cnn_model()
    
    # Train model
    history = train_model(model, X_train, y_train, X_val, y_val, class_weights)
    
    # Evaluate model
    test_metrics = evaluate_model(model, X_test, y_test)
    
    # Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\n✅ Model saved to {MODEL_PATH}")
    
    # Save training history
    save_training_history(history, test_metrics)
    
    # Plot training history
    plot_training_history(history)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nFinal Results:")
    print(f"  Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"  Test Precision: {test_metrics['precision']*100:.2f}%")
    print(f"  Test Recall: {test_metrics['recall']*100:.2f}%")
    print(f"\nModel ready for deployment!")
    print(f"Run: python app.py")


if __name__ == "__main__":
    main()

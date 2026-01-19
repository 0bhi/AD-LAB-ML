"""
Cat vs Dog Image Classification Prediction Module
"""

import os
import cv2
import numpy as np
import joblib
import tensorflow as tf

# Configuration
IMG_SIZE = 64
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
CLASS_NAMES = ['Cat', 'Dog']


def load_models():
    """Load all trained models."""
    models = {}
    
    # Load scaler
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    
    # Load SVM
    svm_path = os.path.join(MODELS_DIR, 'svm_model.pkl')
    if os.path.exists(svm_path):
        models['svm'] = {'model': joblib.load(svm_path), 'scaler': scaler}
    
    # Load Random Forest
    rf_path = os.path.join(MODELS_DIR, 'random_forest_model.pkl')
    if os.path.exists(rf_path):
        models['random_forest'] = {'model': joblib.load(rf_path), 'scaler': scaler}
    
    # Load Logistic Regression
    lr_path = os.path.join(MODELS_DIR, 'logistic_regression_model.pkl')
    if os.path.exists(lr_path):
        models['logistic_regression'] = {'model': joblib.load(lr_path), 'scaler': scaler}
    
    # Load K-means
    kmeans_path = os.path.join(MODELS_DIR, 'kmeans_model.pkl')
    kmeans_labels_path = os.path.join(MODELS_DIR, 'kmeans_labels.pkl')
    if os.path.exists(kmeans_path) and os.path.exists(kmeans_labels_path):
        models['kmeans'] = {
            'model': joblib.load(kmeans_path),
            'labels': joblib.load(kmeans_labels_path),
            'scaler': scaler
        }
    
    # Load CNN (try .keras first, then .h5 for backwards compatibility)
    cnn_path = os.path.join(MODELS_DIR, 'cnn_model.keras')
    if not os.path.exists(cnn_path):
        cnn_path = os.path.join(MODELS_DIR, 'cnn_model.h5')
    if os.path.exists(cnn_path):
        models['cnn'] = {'model': tf.keras.models.load_model(cnn_path)}
    
    return models


def preprocess_image(image_path):
    """Preprocess a single image for prediction."""
    img = cv2.imread(image_path)
    
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    return img


def predict_ml(image, model_data):
    """Make prediction using traditional ML model."""
    # Flatten and normalize
    img_flat = image.reshape(1, -1) / 255.0
    
    # Scale
    if model_data.get('scaler'):
        img_flat = model_data['scaler'].transform(img_flat)
    
    # Predict
    model = model_data['model']
    prediction = model.predict(img_flat)[0]
    
    # Get probability if available
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(img_flat)[0]
        confidence = max(proba)
    else:
        confidence = 1.0
    
    return int(prediction), confidence


def predict_kmeans(image, model_data):
    """Make prediction using K-means clustering."""
    # Flatten and normalize
    img_flat = image.reshape(1, -1) / 255.0
    
    # Scale
    if model_data.get('scaler'):
        img_flat = model_data['scaler'].transform(img_flat)
    
    # Predict cluster
    cluster = model_data['model'].predict(img_flat)[0]
    
    # Map cluster to class
    prediction = int(model_data['labels'][cluster])
    
    # Calculate confidence based on distance to cluster center
    distances = model_data['model'].transform(img_flat)[0]
    confidence = 1 / (1 + min(distances))
    
    return prediction, confidence


def predict_cnn(image, model_data):
    """Make prediction using CNN model."""
    # Normalize and add batch dimension
    img_normalized = image / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    # Predict
    prediction = model_data['model'].predict(img_batch, verbose=0)[0]
    class_idx = np.argmax(prediction)
    confidence = prediction[class_idx]
    
    return int(class_idx), float(confidence)


def predict(image_path, model_name, models=None):
    """
    Make prediction on an image using specified model.
    
    Args:
        image_path: Path to the image file
        model_name: Name of the model to use ('svm', 'random_forest', 'logistic_regression', 'kmeans', 'cnn')
        models: Pre-loaded models dictionary (optional)
    
    Returns:
        dict with 'class', 'class_name', 'confidence'
    """
    if models is None:
        models = load_models()
    
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not found. Available models: {list(models.keys())}")
    
    # Preprocess image
    image = preprocess_image(image_path)
    
    # Make prediction based on model type
    if model_name == 'cnn':
        class_idx, confidence = predict_cnn(image, models[model_name])
    elif model_name == 'kmeans':
        class_idx, confidence = predict_kmeans(image, models[model_name])
    else:
        class_idx, confidence = predict_ml(image, models[model_name])
    
    return {
        'class': class_idx,
        'class_name': CLASS_NAMES[class_idx],
        'confidence': round(confidence * 100, 2),
        'model': model_name
    }


def predict_all_models(image_path, models=None):
    """Make predictions using all available models."""
    if models is None:
        models = load_models()
    
    results = {}
    for model_name in models.keys():
        try:
            results[model_name] = predict(image_path, model_name, models)
        except Exception as e:
            results[model_name] = {'error': str(e)}
    
    return results


if __name__ == "__main__":
    # Test prediction
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [model_name]")
        print("Available models: svm, random_forest, logistic_regression, kmeans, cnn")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else None
    
    models = load_models()
    print(f"Loaded models: {list(models.keys())}")
    
    if model_name:
        result = predict(image_path, model_name, models)
        print(f"\nPrediction ({model_name}): {result['class_name']} ({result['confidence']}% confidence)")
    else:
        results = predict_all_models(image_path, models)
        print("\nPredictions from all models:")
        for name, result in results.items():
            if 'error' in result:
                print(f"  {name}: Error - {result['error']}")
            else:
                print(f"  {name}: {result['class_name']} ({result['confidence']}% confidence)")


"""
Cat vs Dog Image Classification Training Script
Models: SVM, Random Forest, Logistic Regression, CNN, K-means
"""

import os
import cv2
import numpy as np
import pickle
import joblib
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

# Configuration
IMG_SIZE = 64
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'train')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Create models directory if not exists
os.makedirs(MODELS_DIR, exist_ok=True)


def load_and_preprocess_images():
    """Load images from data directory and preprocess them."""
    images = []
    labels = []
    
    categories = ['cats', 'dogs']
    
    for label, category in enumerate(categories):
        category_path = os.path.join(DATA_DIR, category)
        
        if not os.path.exists(category_path):
            print(f"Warning: {category_path} does not exist. Creating directory...")
            os.makedirs(category_path, exist_ok=True)
            continue
            
        files = os.listdir(category_path)
        print(f"Loading {len(files)} {category} images...")
        
        for img_name in tqdm(files, desc=f"Processing {category}"):
            try:
                img_path = os.path.join(category_path, img_name)
                img = cv2.imread(img_path)
                
                if img is None:
                    continue
                    
                # Resize image
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                
                images.append(img)
                labels.append(label)
                
            except Exception as e:
                print(f"Error processing {img_name}: {e}")
                continue
    
    return np.array(images), np.array(labels)


def prepare_data_for_ml(images, labels):
    """Prepare data for traditional ML models (flatten images)."""
    # Flatten images
    X_flat = images.reshape(images.shape[0], -1)
    
    # Normalize
    X_flat = X_flat / 255.0
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_flat, labels, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
    
    return X_train_scaled, X_test_scaled, y_train, y_test


def prepare_data_for_cnn(images, labels):
    """Prepare data for CNN model."""
    # Normalize
    X = images / 255.0
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42
    )
    
    # Convert labels to categorical
    y_train_cat = to_categorical(y_train, 2)
    y_test_cat = to_categorical(y_test, 2)
    
    return X_train, X_test, y_train_cat, y_test_cat, y_test


def train_svm(X_train, X_test, y_train, y_test):
    """Train SVM classifier."""
    print("\n" + "="*50)
    print("Training SVM Classifier...")
    print("="*50)
    
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
    svm.fit(X_train, y_train)
    
    # Evaluate
    y_pred = svm.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"SVM Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    # Save model
    joblib.dump(svm, os.path.join(MODELS_DIR, 'svm_model.pkl'))
    print("SVM model saved!")
    
    return svm, accuracy


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest classifier."""
    print("\n" + "="*50)
    print("Training Random Forest Classifier...")
    print("="*50)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Random Forest Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    # Save model
    joblib.dump(rf, os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
    print("Random Forest model saved!")
    
    return rf, accuracy


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression classifier."""
    print("\n" + "="*50)
    print("Training Logistic Regression Classifier...")
    print("="*50)
    
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    
    # Evaluate
    y_pred = lr.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Logistic Regression Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    # Save model
    joblib.dump(lr, os.path.join(MODELS_DIR, 'logistic_regression_model.pkl'))
    print("Logistic Regression model saved!")
    
    return lr, accuracy


def train_kmeans(X_train, X_test, y_train, y_test):
    """Train K-means clustering for classification."""
    print("\n" + "="*50)
    print("Training K-means Clustering...")
    print("="*50)
    
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(X_train)
    
    # Predict clusters
    train_clusters = kmeans.predict(X_train)
    test_clusters = kmeans.predict(X_test)
    
    # Map clusters to labels (find best mapping)
    from scipy.stats import mode
    cluster_labels = np.zeros(2)
    for i in range(2):
        mask = train_clusters == i
        if np.sum(mask) > 0:
            cluster_labels[i] = mode(y_train[mask], keepdims=True)[0][0]
    
    # Convert cluster predictions to class predictions
    y_pred = np.array([cluster_labels[c] for c in test_clusters])
    accuracy = accuracy_score(y_test, y_pred)
    print(f"K-means Accuracy: {accuracy:.4f}")
    
    # Save model and cluster mapping
    joblib.dump(kmeans, os.path.join(MODELS_DIR, 'kmeans_model.pkl'))
    joblib.dump(cluster_labels, os.path.join(MODELS_DIR, 'kmeans_labels.pkl'))
    print("K-means model saved!")
    
    return kmeans, accuracy


def build_cnn_model():
    """Build CNN architecture."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_cnn(X_train, X_test, y_train_cat, y_test_cat, y_test):
    """Train CNN classifier."""
    print("\n" + "="*50)
    print("Training CNN Classifier...")
    print("="*50)
    
    model = build_cnn_model()
    model.summary()
    
    # Train
    history = model.fit(
        X_train, y_train_cat,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    # Evaluate
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nCNN Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    # Save model (use native Keras format)
    model.save(os.path.join(MODELS_DIR, 'cnn_model.keras'))
    print("CNN model saved!")
    
    return model, accuracy


def create_sample_data():
    """Create sample synthetic data for demonstration if no real data exists."""
    print("\nNo training data found. Creating synthetic sample data for demonstration...")
    
    cats_dir = os.path.join(DATA_DIR, 'cats')
    dogs_dir = os.path.join(DATA_DIR, 'dogs')
    os.makedirs(cats_dir, exist_ok=True)
    os.makedirs(dogs_dir, exist_ok=True)
    
    # Create synthetic images (random noise with different color patterns)
    np.random.seed(42)
    
    for i in range(50):
        # Cat-like images (more blue/gray tones)
        cat_img = np.random.randint(50, 150, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        cat_img[:, :, 0] = np.clip(cat_img[:, :, 0] + 30, 0, 255)  # More blue
        cv2.imwrite(os.path.join(cats_dir, f'cat_{i}.jpg'), cat_img)
        
        # Dog-like images (more brown/warm tones)
        dog_img = np.random.randint(80, 180, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        dog_img[:, :, 2] = np.clip(dog_img[:, :, 2] + 40, 0, 255)  # More red
        cv2.imwrite(os.path.join(dogs_dir, f'dog_{i}.jpg'), dog_img)
    
    print(f"Created 50 sample cat images in {cats_dir}")
    print(f"Created 50 sample dog images in {dogs_dir}")
    print("\nNote: Replace these with real cat/dog images for better results!")


def main():
    """Main training function."""
    print("="*60)
    print("CAT vs DOG IMAGE CLASSIFICATION - MODEL TRAINING")
    print("="*60)
    
    # Load data
    images, labels = load_and_preprocess_images()
    
    if len(images) == 0:
        create_sample_data()
        images, labels = load_and_preprocess_images()
    
    if len(images) == 0:
        print("Error: No images found even after creating sample data!")
        return
    
    print(f"\nTotal images loaded: {len(images)}")
    print(f"Cats: {np.sum(labels == 0)}, Dogs: {np.sum(labels == 1)}")
    
    # Prepare data for ML models
    X_train_ml, X_test_ml, y_train_ml, y_test_ml = prepare_data_for_ml(images, labels)
    
    # Prepare data for CNN
    X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn, y_test_orig = prepare_data_for_cnn(images, labels)
    
    # Train all models
    results = {}
    
    # Traditional ML models
    _, results['SVM'] = train_svm(X_train_ml, X_test_ml, y_train_ml, y_test_ml)
    _, results['Random Forest'] = train_random_forest(X_train_ml, X_test_ml, y_train_ml, y_test_ml)
    _, results['Logistic Regression'] = train_logistic_regression(X_train_ml, X_test_ml, y_train_ml, y_test_ml)
    _, results['K-means'] = train_kmeans(X_train_ml, X_test_ml, y_train_ml, y_test_ml)
    
    # CNN
    _, results['CNN'] = train_cnn(X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn, y_test_orig)
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    for model_name, accuracy in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{model_name}: {accuracy:.4f}")
    
    print(f"\nAll models saved to: {MODELS_DIR}")
    print("Training complete!")


if __name__ == "__main__":
    main()


# Machine Learning: Classification & Regression

A comprehensive ML project featuring:
1. **Image Classification** - Classify images as cats or dogs using SVM, Random Forest, Logistic Regression, CNN, and K-means
2. **Stock Price Prediction** - Predict stock prices using Linear Regression and LSTM models

## Project Structure

```
machine learning/
├── classification/
│   ├── data/
│   │   ├── train/
│   │   │   ├── cats/
│   │   │   └── dogs/
│   │   └── test/
│   ├── models/
│   ├── train_models.py
│   └── predict.py
├── regression/
│   ├── data/
│   ├── models/
│   ├── train_linear.py
│   ├── train_lstm.py
│   └── predict.py
├── static/
│   ├── css/
│   ├── js/
│   └── uploads/
├── templates/
├── app.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train Classification Models
```bash
python classification/train_models.py
```

### 2. Train Regression Models
```bash
python regression/train_linear.py
python regression/train_lstm.py
```

### 3. Run the Web Application
```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

## Dataset

### Classification
- Place cat images in `classification/data/train/cats/`
- Place dog images in `classification/data/train/dogs/`
- Supported formats: JPG, JPEG, PNG

### Regression
- Stock data is automatically fetched using yfinance API
- Default stock: AAPL (Apple Inc.)

## Models

### Classification Models
- **SVM** - Support Vector Machine with RBF kernel
- **Random Forest** - Ensemble of decision trees
- **Logistic Regression** - Binary classification
- **CNN** - Convolutional Neural Network (Deep Learning)
- **K-means** - Clustering-based classification

### Regression Models
- **Linear Regression** - Simple linear model
- **LSTM** - Long Short-Term Memory neural network


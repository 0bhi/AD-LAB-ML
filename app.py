"""
Flask Backend for ML Classification and Regression
"""

import os
import sys
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np

# Add project directories to path
sys.path.insert(0, os.path.dirname(__file__))

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Global model storage
classification_models = None
regression_models = None


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_classification_models():
    """Load classification models."""
    global classification_models
    if classification_models is None:
        try:
            from classification.predict import load_models
            classification_models = load_models()
            print(f"Loaded classification models: {list(classification_models.keys())}")
        except Exception as e:
            print(f"Error loading classification models: {e}")
            classification_models = {}
    return classification_models


def load_regression_models():
    """Load regression models."""
    global regression_models
    if regression_models is None:
        try:
            from regression.predict import load_models
            regression_models = load_models()
            print(f"Loaded regression models: {list(regression_models.keys())}")
        except Exception as e:
            print(f"Error loading regression models: {e}")
            regression_models = {}
    return regression_models


# ==================== Routes ====================

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/classification')
def classification_page():
    """Classification page."""
    models = load_classification_models()
    return render_template('classification.html', models=list(models.keys()))


@app.route('/regression')
def regression_page():
    """Regression page."""
    models = load_regression_models()
    return render_template('regression.html', models=list(models.keys()))


# ==================== API Endpoints ====================

@app.route('/api/classification/models', methods=['GET'])
def get_classification_models():
    """Get available classification models."""
    models = load_classification_models()
    return jsonify({
        'models': list(models.keys()),
        'status': 'success'
    })


@app.route('/api/classification/predict', methods=['POST'])
def classify_image():
    """Classify uploaded image."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    model_name = request.form.get('model', 'svm')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: png, jpg, jpeg, gif'}), 400
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load models and predict
        models = load_classification_models()
        
        if not models:
            return jsonify({
                'error': 'No models available. Please train models first using: python classification/train_models.py'
            }), 500
        
        from classification.predict import predict, predict_all_models
        
        if model_name == 'all':
            results = predict_all_models(filepath, models)
            return jsonify({
                'status': 'success',
                'results': results,
                'image_url': f'/static/uploads/{filename}'
            })
        else:
            result = predict(filepath, model_name, models)
            return jsonify({
                'status': 'success',
                'result': result,
                'image_url': f'/static/uploads/{filename}'
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/regression/models', methods=['GET'])
def get_regression_models():
    """Get available regression models."""
    models = load_regression_models()
    return jsonify({
        'models': list(models.keys()),
        'status': 'success'
    })


@app.route('/api/regression/predict', methods=['POST'])
def predict_stock():
    """Predict stock prices."""
    data = request.get_json()
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    ticker = data.get('ticker', 'AAPL')
    model_name = data.get('model', 'linear')
    days_ahead = data.get('days', 7)
    
    try:
        models = load_regression_models()
        
        if not models:
            return jsonify({
                'error': 'No models available. Please train models first using: python regression/train_linear.py and python regression/train_lstm.py'
            }), 500
        
        from regression.predict import predict_future, compare_models
        
        if model_name == 'all':
            results = compare_models(ticker, days_ahead, models)
            return jsonify({
                'status': 'success',
                'results': results
            })
        else:
            result = predict_future(ticker, model_name, days_ahead, models)
            return jsonify({
                'status': 'success',
                'result': result
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stock/history', methods=['GET'])
def get_stock_history():
    """Get historical stock data for visualization."""
    ticker = request.args.get('ticker', 'AAPL')
    period = request.args.get('period', '1y')
    
    try:
        import yfinance as yf
        
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        if df.empty:
            return jsonify({'error': f'No data found for ticker: {ticker}'}), 404
        
        return jsonify({
            'status': 'success',
            'ticker': ticker,
            'data': {
                'dates': df.index.strftime('%Y-%m-%d').tolist(),
                'open': df['Open'].tolist(),
                'high': df['High'].tolist(),
                'low': df['Low'].tolist(),
                'close': df['Close'].tolist(),
                'volume': df['Volume'].tolist()
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== Error Handlers ====================

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("="*60)
    print("ML Classification & Regression Web Application")
    print("="*60)
    print("\nStarting server...")
    print("Open http://localhost:5000 in your browser")
    print("\nAvailable endpoints:")
    print("  - /                     : Home page")
    print("  - /classification       : Cat/Dog classification")
    print("  - /regression           : Stock price prediction")
    print("  - /api/classification/* : Classification API")
    print("  - /api/regression/*     : Regression API")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)


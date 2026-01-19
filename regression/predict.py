"""
Stock Price Prediction Module
"""

import os
import numpy as np
import pandas as pd
import joblib
import yfinance as yf
import tensorflow as tf
from datetime import datetime, timedelta

# Configuration
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')


def load_models():
    """Load trained regression models."""
    models = {}
    
    # Load Linear Regression
    lr_path = os.path.join(MODELS_DIR, 'linear_regression_model.pkl')
    if os.path.exists(lr_path):
        models['linear'] = {
            'model': joblib.load(lr_path),
            'scaler_X': joblib.load(os.path.join(MODELS_DIR, 'linear_scaler_X.pkl')),
            'scaler_y': joblib.load(os.path.join(MODELS_DIR, 'linear_scaler_y.pkl')),
            'config': joblib.load(os.path.join(MODELS_DIR, 'linear_config.pkl'))
        }
    
    # Load LSTM (try .keras first, then .h5 for backwards compatibility)
    lstm_path = os.path.join(MODELS_DIR, 'lstm_model.keras')
    if not os.path.exists(lstm_path):
        lstm_path = os.path.join(MODELS_DIR, 'lstm_model.h5')
    if os.path.exists(lstm_path):
        models['lstm'] = {
            'model': tf.keras.models.load_model(lstm_path),
            'scaler': joblib.load(os.path.join(MODELS_DIR, 'lstm_scaler.pkl')),
            'config': joblib.load(os.path.join(MODELS_DIR, 'lstm_config.pkl'))
        }
    
    return models


def fetch_recent_data(ticker, days=100):
    """Fetch recent stock data for prediction."""
    stock = yf.Ticker(ticker)
    df = stock.history(period=f'{days}d')
    return df


def predict_linear(model_data, recent_prices):
    """Make prediction using Linear Regression."""
    look_back = model_data['config']['look_back']
    
    if len(recent_prices) < look_back:
        raise ValueError(f"Need at least {look_back} days of data")
    
    # Prepare input
    X = recent_prices[-look_back:].reshape(1, -1)
    X_scaled = model_data['scaler_X'].transform(X)
    
    # Predict
    y_pred_scaled = model_data['model'].predict(X_scaled)
    y_pred = model_data['scaler_y'].inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]
    
    return float(y_pred)


def predict_lstm(model_data, recent_prices):
    """Make prediction using LSTM."""
    look_back = model_data['config']['look_back']
    
    if len(recent_prices) < look_back:
        raise ValueError(f"Need at least {look_back} days of data")
    
    # Prepare input
    X = recent_prices[-look_back:].reshape(-1, 1)
    X_scaled = model_data['scaler'].transform(X)
    X_lstm = X_scaled.reshape(1, look_back, 1)
    
    # Predict
    y_pred_scaled = model_data['model'].predict(X_lstm, verbose=0)
    y_pred = model_data['scaler'].inverse_transform(y_pred_scaled)[0, 0]
    
    return float(y_pred)


def predict_future(ticker, model_name, days_ahead=7, models=None):
    """
    Predict future stock prices.
    
    Args:
        ticker: Stock ticker symbol
        model_name: 'linear' or 'lstm'
        days_ahead: Number of days to predict ahead
        models: Pre-loaded models (optional)
    
    Returns:
        dict with predictions and historical data
    """
    if models is None:
        models = load_models()
    
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(models.keys())}")
    
    model_data = models[model_name]
    look_back = model_data['config']['look_back']
    
    # Fetch recent data
    df = fetch_recent_data(ticker, days=look_back + 30)
    recent_prices = df['Close'].values
    
    # Historical data for chart
    historical = {
        'dates': df.index.strftime('%Y-%m-%d').tolist()[-60:],
        'prices': df['Close'].values[-60:].tolist()
    }
    
    # Make predictions
    predictions = []
    current_prices = recent_prices.copy()
    
    for i in range(days_ahead):
        if model_name == 'linear':
            pred = predict_linear(model_data, current_prices)
        else:
            pred = predict_lstm(model_data, current_prices)
        
        predictions.append(pred)
        current_prices = np.append(current_prices, pred)
    
    # Generate future dates
    last_date = df.index[-1]
    future_dates = []
    for i in range(1, days_ahead + 1):
        future_date = last_date + timedelta(days=i)
        # Skip weekends
        while future_date.weekday() >= 5:
            future_date += timedelta(days=1)
        future_dates.append(future_date.strftime('%Y-%m-%d'))
    
    return {
        'ticker': ticker,
        'model': model_name,
        'current_price': float(recent_prices[-1]),
        'predictions': predictions,
        'future_dates': future_dates,
        'historical': historical
    }


def compare_models(ticker, days_ahead=7, models=None):
    """Compare predictions from both models."""
    if models is None:
        models = load_models()
    
    results = {}
    
    for model_name in models.keys():
        try:
            results[model_name] = predict_future(ticker, model_name, days_ahead, models)
        except Exception as e:
            results[model_name] = {'error': str(e)}
    
    return results


if __name__ == "__main__":
    import sys
    
    ticker = sys.argv[1] if len(sys.argv) > 1 else 'AAPL'
    model_name = sys.argv[2] if len(sys.argv) > 2 else None
    
    models = load_models()
    print(f"Loaded models: {list(models.keys())}")
    
    if model_name:
        result = predict_future(ticker, model_name, days_ahead=7, models=models)
        print(f"\n{ticker} Price Predictions ({model_name}):")
        print(f"Current Price: ${result['current_price']:.2f}")
        for date, pred in zip(result['future_dates'], result['predictions']):
            print(f"  {date}: ${pred:.2f}")
    else:
        results = compare_models(ticker, days_ahead=7, models=models)
        print(f"\n{ticker} Price Predictions (All Models):")
        for name, result in results.items():
            if 'error' in result:
                print(f"\n{name}: Error - {result['error']}")
            else:
                print(f"\n{name}:")
                print(f"  Current: ${result['current_price']:.2f}")
                for date, pred in zip(result['future_dates'], result['predictions']):
                    print(f"  {date}: ${pred:.2f}")


"""
Stock Price Prediction using Linear Regression
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from datetime import datetime, timedelta

# Configuration
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def fetch_stock_data(ticker='AAPL', period='5y'):
    """Fetch historical stock data using yfinance."""
    print(f"Fetching {ticker} stock data for {period}...")
    
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    
    if df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")
    
    # Save raw data
    df.to_csv(os.path.join(DATA_DIR, f'{ticker}_raw.csv'))
    print(f"Data saved to {DATA_DIR}/{ticker}_raw.csv")
    
    return df


def preprocess_data(df):
    """Preprocess stock data for Linear Regression."""
    # Use closing price
    data = df[['Close']].copy()
    data = data.dropna()
    
    # Create features: use previous N days to predict next day
    look_back = 30
    
    X = []
    y = []
    
    for i in range(look_back, len(data)):
        X.append(data['Close'].iloc[i-look_back:i].values)
        y.append(data['Close'].iloc[i])
    
    X = np.array(X)
    y = np.array(y)
    
    # Scale data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, shuffle=False
    )
    
    return X_train, X_test, y_train, y_test, scaler_X, scaler_y, look_back


def train_linear_regression(X_train, X_test, y_train, y_test, scaler_y):
    """Train Linear Regression model."""
    print("\n" + "="*50)
    print("Training Linear Regression Model...")
    print("="*50)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Inverse transform for actual values
    y_train_actual = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_train_pred_actual = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
    y_test_pred_actual = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train_actual, y_train_pred_actual))
    test_rmse = np.sqrt(mean_squared_error(y_test_actual, y_test_pred_actual))
    train_mae = mean_absolute_error(y_train_actual, y_train_pred_actual)
    test_mae = mean_absolute_error(y_test_actual, y_test_pred_actual)
    train_r2 = r2_score(y_train_actual, y_train_pred_actual)
    test_r2 = r2_score(y_test_actual, y_test_pred_actual)
    
    print(f"\nTraining Metrics:")
    print(f"  RMSE: ${train_rmse:.2f}")
    print(f"  MAE: ${train_mae:.2f}")
    print(f"  R² Score: {train_r2:.4f}")
    
    print(f"\nTest Metrics:")
    print(f"  RMSE: ${test_rmse:.2f}")
    print(f"  MAE: ${test_mae:.2f}")
    print(f"  R² Score: {test_r2:.4f}")
    
    return model, {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'y_test_actual': y_test_actual,
        'y_test_pred': y_test_pred_actual
    }


def plot_results(metrics, ticker):
    """Plot actual vs predicted prices."""
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(metrics['y_test_actual'], label='Actual', color='blue', alpha=0.7)
    plt.plot(metrics['y_test_pred'], label='Predicted', color='red', alpha=0.7)
    plt.title(f'{ticker} Stock Price - Linear Regression')
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.scatter(metrics['y_test_actual'], metrics['y_test_pred'], alpha=0.5)
    plt.plot([min(metrics['y_test_actual']), max(metrics['y_test_actual'])],
             [min(metrics['y_test_actual']), max(metrics['y_test_actual'])],
             'r--', label='Perfect Prediction')
    plt.title('Actual vs Predicted')
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(DATA_DIR, f'{ticker}_linear_regression_results.png'), dpi=150)
    plt.close()
    print(f"\nResults plot saved to {DATA_DIR}/{ticker}_linear_regression_results.png")


def main(ticker='AAPL'):
    """Main training function."""
    print("="*60)
    print("STOCK PRICE PREDICTION - LINEAR REGRESSION")
    print("="*60)
    
    # Fetch data
    df = fetch_stock_data(ticker)
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    
    # Preprocess
    X_train, X_test, y_train, y_test, scaler_X, scaler_y, look_back = preprocess_data(df)
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Look-back period: {look_back} days")
    
    # Train model
    model, metrics = train_linear_regression(X_train, X_test, y_train, y_test, scaler_y)
    
    # Plot results
    plot_results(metrics, ticker)
    
    # Save model and scalers
    joblib.dump(model, os.path.join(MODELS_DIR, 'linear_regression_model.pkl'))
    joblib.dump(scaler_X, os.path.join(MODELS_DIR, 'linear_scaler_X.pkl'))
    joblib.dump(scaler_y, os.path.join(MODELS_DIR, 'linear_scaler_y.pkl'))
    joblib.dump({'look_back': look_back, 'ticker': ticker}, os.path.join(MODELS_DIR, 'linear_config.pkl'))
    
    print(f"\nModel saved to {MODELS_DIR}/linear_regression_model.pkl")
    print("Training complete!")
    
    return model, metrics


if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else 'AAPL'
    main(ticker)


"""
Stock Price Prediction using LSTM (Long Short-Term Memory)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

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
    
    return df


def preprocess_data_lstm(df, look_back=60):
    """Preprocess stock data for LSTM."""
    # Use closing price
    data = df[['Close']].copy()
    data = data.dropna()
    
    # Scale data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Create sequences
    X = []
    y = []
    
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])
    
    X = np.array(X)
    y = np.array(y)
    
    # Reshape X for LSTM [samples, time steps, features]
    X = X.reshape((X.shape[0], X.shape[1], 1))
    
    # Split data (80% train, 20% test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    return X_train, X_test, y_train, y_test, scaler, look_back


def build_lstm_model(look_back):
    """Build LSTM model architecture."""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        
        LSTM(50, return_sequences=True),
        Dropout(0.2),
        
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        
        Dense(25, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model


def train_lstm(X_train, X_test, y_train, y_test, scaler, look_back):
    """Train LSTM model."""
    print("\n" + "="*50)
    print("Training LSTM Model...")
    print("="*50)
    
    model = build_lstm_model(look_back)
    model.summary()
    
    # Callbacks - Stop early if not improving
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,  # Stop if no improvement for 5 epochs
        min_delta=0.0001,  # Minimum change to qualify as improvement
        restore_best_weights=True,
        verbose=1
    )
    
    checkpoint = ModelCheckpoint(
        os.path.join(MODELS_DIR, 'lstm_best.keras'),
        monitor='val_loss',
        save_best_only=True
    )
    
    # Train - Will stop early if model stops improving
    history = model.fit(
        X_train, y_train,
        epochs=50,  # Reduced max epochs
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    # Predictions
    y_train_pred = model.predict(X_train, verbose=0)
    y_test_pred = model.predict(X_test, verbose=0)
    
    # Inverse transform
    y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_train_pred_actual = scaler.inverse_transform(y_train_pred).flatten()
    y_test_pred_actual = scaler.inverse_transform(y_test_pred).flatten()
    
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
    
    return model, history, {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'y_test_actual': y_test_actual,
        'y_test_pred': y_test_pred_actual
    }


def plot_results(metrics, history, ticker):
    """Plot training history and predictions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Training history - Loss
    axes[0, 0].plot(history.history['loss'], label='Training Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('Model Loss During Training')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss (MSE)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Training history - MAE
    axes[0, 1].plot(history.history['mae'], label='Training MAE')
    axes[0, 1].plot(history.history['val_mae'], label='Validation MAE')
    axes[0, 1].set_title('Model MAE During Training')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Actual vs Predicted
    axes[1, 0].plot(metrics['y_test_actual'], label='Actual', color='blue', alpha=0.7)
    axes[1, 0].plot(metrics['y_test_pred'], label='Predicted', color='red', alpha=0.7)
    axes[1, 0].set_title(f'{ticker} Stock Price - LSTM Prediction')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Price ($)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Scatter plot
    axes[1, 1].scatter(metrics['y_test_actual'], metrics['y_test_pred'], alpha=0.5)
    axes[1, 1].plot([min(metrics['y_test_actual']), max(metrics['y_test_actual'])],
                    [min(metrics['y_test_actual']), max(metrics['y_test_actual'])],
                    'r--', label='Perfect Prediction')
    axes[1, 1].set_title('Actual vs Predicted')
    axes[1, 1].set_xlabel('Actual Price ($)')
    axes[1, 1].set_ylabel('Predicted Price ($)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(DATA_DIR, f'{ticker}_lstm_results.png'), dpi=150)
    plt.close()
    print(f"\nResults plot saved to {DATA_DIR}/{ticker}_lstm_results.png")


def main(ticker='AAPL'):
    """Main training function."""
    print("="*60)
    print("STOCK PRICE PREDICTION - LSTM MODEL")
    print("="*60)
    
    # Fetch data
    df = fetch_stock_data(ticker)
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    
    # Preprocess
    look_back = 60
    X_train, X_test, y_train, y_test, scaler, look_back = preprocess_data_lstm(df, look_back)
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Look-back period: {look_back} days")
    print(f"Input shape: {X_train.shape}")
    
    # Train model
    model, history, metrics = train_lstm(X_train, X_test, y_train, y_test, scaler, look_back)
    
    # Plot results
    plot_results(metrics, history, ticker)
    
    # Save model and scaler (use native Keras format)
    model.save(os.path.join(MODELS_DIR, 'lstm_model.keras'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'lstm_scaler.pkl'))
    joblib.dump({'look_back': look_back, 'ticker': ticker}, os.path.join(MODELS_DIR, 'lstm_config.pkl'))
    
    print(f"\nModel saved to {MODELS_DIR}/lstm_model.keras")
    print("Training complete!")
    
    return model, metrics


if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else 'AAPL'
    main(ticker)


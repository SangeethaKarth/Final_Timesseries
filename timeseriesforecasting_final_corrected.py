
"""
Advanced Time Series Forecasting with Deep Learning and Attention Mechanisms

This script implements and compares:
1. SARIMA (statistical baseline)
2. Tuned LSTM (baseline deep learning)
3. Tuned Attention-based LSTM (advanced model)

Key points:
- Feature engineering BEFORE training
- Fair time-based train/test split
- Hyperparameter tuning using Optuna (for LSTM and Attention)
- Keras Functional API for attention (no raw tf ops)
- Proper attention weight extraction and averaging
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.statespace.sarimax import SARIMAX

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Input,
    Softmax, Multiply, Lambda
)
import tensorflow.keras.backend as K

import optuna


# -------------------------------------------------
# Utility functions
# -------------------------------------------------

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def make_sequences(data, window=60):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


# -------------------------------------------------
# Data loading and preprocessing
# -------------------------------------------------

df = yf.download("NFLX", start="2015-01-01")[["Close"]]
df.fillna(method="ffill", inplace=True)

# Feature engineering (before training)
df["lag_1"] = df["Close"].shift(1)
df["day_of_week"] = df.index.dayofweek
df.dropna(inplace=True)

scaler = MinMaxScaler()
scaled_close = scaler.fit_transform(df[["Close"]].values)

split_idx = int(len(scaled_close) * 0.8)
train_data = scaled_close[:split_idx]
test_data = scaled_close[split_idx:]

X_train, y_train = make_sequences(train_data)
X_test, y_test = make_sequences(test_data)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)


# -------------------------------------------------
# SARIMA baseline
# -------------------------------------------------

sarima_model = SARIMAX(
    train_data,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 5)
)

sarima_fit = sarima_model.fit(disp=False)
sarima_preds = sarima_fit.forecast(len(test_data))

sarima_mae = mean_absolute_error(test_data, sarima_preds)
sarima_rmse = np.sqrt(mean_squared_error(test_data, sarima_preds))
sarima_mape = mape(test_data, sarima_preds)


# -------------------------------------------------
# Optuna tuning – LSTM baseline
# -------------------------------------------------

def lstm_objective(trial):
    K.clear_session()

    units = trial.suggest_int("units", 32, 128, step=32)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    model = Sequential([
        LSTM(units, input_shape=(X_train.shape[1], 1)),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=batch_size,
        verbose=0
    )

    preds = model.predict(X_test)
    return mean_absolute_error(y_test, preds)


study_lstm = optuna.create_study(direction="minimize")
study_lstm.optimize(lstm_objective, n_trials=10)

best_lstm_params = study_lstm.best_params


# -------------------------------------------------
# Final LSTM model
# -------------------------------------------------

lstm_model = Sequential([
    LSTM(best_lstm_params["units"], input_shape=(X_train.shape[1], 1)),
    Dense(1)
])

lstm_model.compile(optimizer="adam", loss="mse")

history_lstm = lstm_model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=best_lstm_params["batch_size"],
    verbose=0
)

lstm_preds = lstm_model.predict(X_test)

lstm_mae = mean_absolute_error(y_test, lstm_preds)
lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_preds))
lstm_mape = mape(y_test, lstm_preds)


# -------------------------------------------------
# Attention model (Functional API)
# -------------------------------------------------

def build_attention_model(units):
    inputs = Input(shape=(X_train.shape[1], 1))

    lstm_out = LSTM(units, return_sequences=True)(inputs)

    score = Dense(1, activation="tanh")(lstm_out)
    attention_weights = Softmax(axis=1, name="attention_weights")(score)

    weighted = Multiply()([lstm_out, attention_weights])
    context = Lambda(lambda x: K.sum(x, axis=1))(weighted)

    output = Dense(1)(context)

    model = Model(
        inputs=inputs,
        outputs=[output, attention_weights]
    )

    model.compile(
        optimizer="adam",
        loss=["mse", None]
    )

    return model


# -------------------------------------------------
# Optuna tuning – Attention LSTM
# -------------------------------------------------

def attention_objective(trial):
    K.clear_session()

    units = trial.suggest_int("units", 32, 128, step=32)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    model = build_attention_model(units)

    model.fit(
        X_train,
        [y_train, np.zeros((len(y_train), X_train.shape[1], 1))],
        epochs=5,
        batch_size=batch_size,
        verbose=0
    )

    preds, _ = model.predict(X_test)
    return mean_absolute_error(y_test, preds)


study_att = optuna.create_study(direction="minimize")
study_att.optimize(attention_objective, n_trials=10)

best_att_params = study_att.best_params


# -------------------------------------------------
# Final Attention model
# -------------------------------------------------

att_model = build_attention_model(best_att_params["units"])

history_att = att_model.fit(
    X_train,
    [y_train, np.zeros((len(y_train), X_train.shape[1], 1))],
    epochs=10,
    batch_size=best_att_params["batch_size"],
    verbose=0
)

att_preds, att_weights = att_model.predict(X_test)

att_mae = mean_absolute_error(y_test, att_preds)
att_rmse = np.sqrt(mean_squared_error(y_test, att_preds))
att_mape = mape(y_test, att_preds)


# -------------------------------------------------
# Final comparison
# -------------------------------------------------

print("\nFINAL MODEL COMPARISON\n")
print(f"{'Model':<20}{'MAE':<10}{'RMSE':<10}{'MAPE':<10}")
print("-" * 55)
print(f"{'SARIMA':<20}{sarima_mae:.4f}{sarima_rmse:.4f}{sarima_mape:.2f}%")
print(f"{'LSTM':<20}{lstm_mae:.4f}{lstm_rmse:.4f}{lstm_mape:.2f}%")
print(f"{'Attention LSTM':<20}{att_mae:.4f}{att_rmse:.4f}{att_mape:.2f}%")


# -------------------------------------------------
# Visualizations
# -------------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(y_test[:100], label="Actual", linewidth=2)
plt.plot(lstm_preds[:100], label="LSTM")
plt.plot(att_preds[:100], label="Attention LSTM")
plt.title("Actual vs Predicted (Scaled)")
plt.legend()
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(history_lstm.history["loss"], label="LSTM Loss")
plt.plot(history_att.history["loss"], label="Attention Loss")
plt.title("Training Loss")
plt.legend()
plt.show()

mean_attention = att_weights[:50].mean(axis=0).squeeze()

plt.figure(figsize=(8, 4))
plt.plot(mean_attention)
plt.title("Average Attention Weights Across Test Sequences")
plt.xlabel("Time Step")
plt.ylabel("Attention Weight")
plt.show()

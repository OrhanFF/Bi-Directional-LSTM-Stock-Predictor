# -*- coding: utf-8 -*-
"""
Created on Wed Jan  8 15:45:54 2025

@author: orhnf
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Veriyi yükleme (Örnek CSV dosyasından)
data = pd.read_csv('daily_stock_prices_with_technical_indicators.csv')

# 'Close' fiyatını tahmin etmek için gerekli sütunları kullanıyoruz
data = data[['Open', 'High', 'Low', 'Close', 'Volume', 'SMA', 'EMA', 'RSI', 'Upper Band', 'Middle Band', 'Lower Band', 'Stoch SlowK', 'Stoch SlowD']]

# Veriyi normalize etme
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# 2. Veriyi LSTM için uygun hale getirme (Zaman serisi)
def create_dataset(data, time_step=60):
    X, y = [], []
    for i in range(time_step, len(data)):
        X.append(data[i-time_step:i, :])
        y.append(data[i, 3])  # 'Close' sütunu (3. sütun) tahmin edilecek değer
    return np.array(X), np.array(y)

# 3. Zaman sıralı veri bölme
# Eğitim ve test verilerini zaman sıralı şekilde ayırma (data leakage önleniyor)
def create_train_test_split(data, time_step, train_size=0.67):
    split_index = int(len(data) * train_size)
    train_data = data[:split_index]
    test_data = data[split_index + time_step:]  # Çakışmayı önlemek için 'time_step' kadar kaydırıyoruz
    return train_data, test_data

train_data, test_data = create_train_test_split(scaled_data, 60)
X_train, y_train = create_dataset(train_data, 60)
X_test, y_test = create_dataset(test_data, 60)

# X'in boyutunu (samples, time_step, features) formatına getirme
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2])
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2])

# 4. LSTM Modelini Kurma
model = Sequential()

# LSTM katmanları
model.add(LSTM(units=100, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(LSTM(units=100, return_sequences=False))

# Dropout katmanı
model.add(Dropout(0.2))

# Tam bağlantılı (dense) katman
model.add(Dense(units=1))  # Tek bir çıktı değeri ('Close' fiyatı)

# Modeli derleme
model.compile(optimizer='adam', loss='mean_squared_error')

# 5. Modeli eğitme
model.fit(X_train, y_train, epochs=20, batch_size=64)

# 6. Model ile tahmin yapma
y_pred = model.predict(X_test)

# Tahmin sonuçlarını ters çevirmek (normalize edilmiş verileri orijinal skala dönüştürmek)
y_pred_rescaled = scaler.inverse_transform(np.concatenate((np.zeros((y_pred.shape[0], X_test.shape[2]-1)), y_pred), axis=1))[:, -1]
y_test_rescaled = scaler.inverse_transform(np.concatenate((np.zeros((y_test.shape[0], X_test.shape[2]-1)), y_test.reshape(-1, 1)), axis=1))[:, -1]

# 7. Performans Oranı Hesaplama (R^2 ve Mean Absolute Error)
r2 = r2_score(y_test_rescaled, y_pred_rescaled)
mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)

# 8. Sonuçları görselleştirme
plt.figure(figsize=(12, 6))

# Gerçek ve tahmin edilen değerler
plt.plot(y_test_rescaled, label='Gerçek Fiyat')
plt.plot(y_pred_rescaled, label='Tahmin Edilen Fiyat')
plt.title('LSTM Modeli ile Kapanış Fiyatı Tahmini')
plt.legend()
plt.show()

# Performans oranlarını yazdırma
plt.bar(['R^2 Score', 'Mean Absolute Error'], [r2, mae], color=['blue', 'orange'])
plt.title('Model Performansı')
plt.show()

# Performans oranlarını yazdırma
print(f"R^2 Skoru: {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")

# Modeli eğitme
history = model.fit(X_train, y_train, epochs=20, batch_size=64, validation_data=(X_test, y_test))

# Eğitim ve test tahminlerini elde etme
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Normalize edilmiş tahminleri orijinal ölçeğe dönüştürme
y_train_pred_rescaled = scaler.inverse_transform(
    np.concatenate((np.zeros((y_train_pred.shape[0], X_train.shape[2] - 1)), y_train_pred), axis=1)
)[:, -1]
y_train_rescaled = scaler.inverse_transform(
    np.concatenate((np.zeros((y_train.shape[0], X_train.shape[2] - 1)), y_train.reshape(-1, 1)), axis=1)
)[:, -1]

y_test_pred_rescaled = scaler.inverse_transform(
    np.concatenate((np.zeros((y_test_pred.shape[0], X_test.shape[2] - 1)), y_test_pred), axis=1)
)[:, -1]
y_test_rescaled = scaler.inverse_transform(
    np.concatenate((np.zeros((y_test.shape[0], X_test.shape[2] - 1)), y_test.reshape(-1, 1)), axis=1)
)[:, -1]

# Eğitim ve test için R² ve MAE hesaplama
r2_train = r2_score(y_train_rescaled, y_train_pred_rescaled)
mae_train = mean_absolute_error(y_train_rescaled, y_train_pred_rescaled)
r2_test = r2_score(y_test_rescaled, y_test_pred_rescaled)
mae_test = mean_absolute_error(y_test_rescaled, y_test_pred_rescaled)

# Eğitim ve doğrulama kaybını görselleştirme
plt.figure(figsize=(12, 6))

# Loss grafiği
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Eğitim Kaybı (Loss)')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı (Validation Loss)')
plt.title('Eğitim ve Doğrulama Kaybı')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Performans metriklerini çubuk grafik olarak görselleştirme
plt.subplot(1, 2, 2)
plt.bar(['R² (Eğitim)', 'R² (Test)', 'MAE (Eğitim)', 'MAE (Test)'],
        [r2_train, r2_test, mae_train, mae_test], color=['blue', 'orange', 'green', 'red'])
plt.title('Model Performansı')
plt.ylabel('Değerler')

plt.tight_layout()
plt.show()

# Performans oranlarını yazdırma
print(f"Eğitim Verisi R² Skoru: {r2_train:.4f}")
print(f"Eğitim Verisi MAE: {mae_train:.4f}")
print(f"Test Verisi R² Skoru: {r2_test:.4f}")
print(f"Test Verisi MAE: {mae_test:.4f}")

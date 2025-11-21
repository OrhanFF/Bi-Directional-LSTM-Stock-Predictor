import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error, r2_score

# Veriyi Yükle
data = pd.read_csv('daily_stock_prices_with_technical_indicators.csv')

# Gerekli Sütunları Seç
data = data[['Open', 'High', 'Low', 'Close', 'Volume', 'SMA', 'EMA', 'RSI', 
             'Upper Band', 'Middle Band', 'Lower Band', 'Stoch SlowK', 
             'Stoch SlowD', 'Faiz', 'Enflasyon', 'Gayri Safi Yurtiçi Hasıla', 'Korku Endeksi']]

# NaN değerleri temizle (İndikatörlerden gelen boşluklar için)
data.dropna(inplace=True)

# Veriyi Böl (ÖNCE bölüyoruz, sonra ölçekleyeceğiz - Data Leakage'i önlemek için)
train_size = int(len(data) * 0.8)
train_data = data.iloc[:train_size]
test_data = data.iloc[train_size:]

# Scaler'ları Tanımla
# Hedef değişken (Close) için ayrı scaler
close_scaler = MinMaxScaler(feature_range=(0, 1))
# Diğer özellikler için ayrı scaler
feature_scaler = MinMaxScaler(feature_range=(0, 1))

# EĞİTİM verisine göre Scaler'ı eğit (fit)
# Close sütunu
train_close_scaled = close_scaler.fit_transform(train_data[['Close']])
# Diğer sütunlar (Close hariç)
train_features_scaled = feature_scaler.fit_transform(train_data.drop(columns=['Close']))

# TEST verisini, eğitimden öğrendiğimiz scaler ile dönüştür (sadece transform)
test_close_scaled = close_scaler.transform(test_data[['Close']])
test_features_scaled = feature_scaler.transform(test_data.drop(columns=['Close']))

# Ölçeklenmiş verileri birleştir (Eğitim ve Test için ayrı ayrı)
train_scaled_final = np.hstack((train_features_scaled, train_close_scaled))
test_scaled_final = np.hstack((test_features_scaled, test_close_scaled))

# Veri Seti Oluşturma Fonksiyonu
def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, :])
        y.append(dataset[i, -1])  # Close_Scaled sütunu (son sütun)
    return np.array(X), np.array(y)

time_step = 60

# Eğitim ve Test setlerini oluştur
X_train, y_train = create_dataset(train_scaled_final, time_step)
X_test, y_test = create_dataset(test_scaled_final, time_step)

# LSTM için boyutlandırma (Samples, Time Steps, Features)
# Not: create_dataset zaten 3D döndürür ama emin olmak için:
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2])
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2])

# Model
model = Sequential()
model.add(LSTM(units=100, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2)) # Dropout'u katmanlar arasına koymak genelde daha iyidir
model.add(LSTM(units=100, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error')

# Modeli Eğit
model.fit(X_train, y_train, epochs=20, batch_size=64, verbose=1)

# Tahmin Yap
y_pred = model.predict(X_test)

# Ölçekleri Geri Çevir
y_pred_rescaled = close_scaler.inverse_transform(y_pred)
y_test_rescaled = close_scaler.inverse_transform(y_test.reshape(-1, 1))

# Performans Metrikleri
r2 = r2_score(y_test_rescaled, y_pred_rescaled)
mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)

print(f"R^2 Skoru: {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")

# Grafik
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(y_test_rescaled, label='Gerçek Fiyat')
plt.plot(y_pred_rescaled, label='Tahmin Edilen Fiyat')
plt.title('LSTM Tahmini')
plt.legend()
plt.subplot(1, 2, 2)
plt.bar(['R^2', 'MAE'], [r2, mae], color=['blue', 'orange'])
plt.title('Performans')
plt.tight_layout()
plt.show()

# --- GELECEK TAHMİNİ KISMI (DÜZELTİLDİ) ---
# Son 60 günü almak için tüm veriyi birleştirip sonundan çekiyoruz
full_data_scaled = np.vstack((train_scaled_final, test_scaled_final))
last_sequence = full_data_scaled[-time_step:] # Son 60 gün
last_sequence = last_sequence.reshape(1, time_step, last_sequence.shape[1])

next_day_pred = model.predict(last_sequence)
next_day_pred_rescaled = close_scaler.inverse_transform(next_day_pred)

print(f"Bir Sonraki Gün Tahmini: {next_day_pred_rescaled[0][0]:.2f}")
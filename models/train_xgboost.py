import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# 1. VERİ YÜKLEME VE ÖN İŞLEME
# CSV dosyasını yükleyip eksik verileri ileri dolduruyoruz.
data = pd.read_csv("daily_stock_prices_with_technical_indicators.csv", index_col=0, parse_dates=True)
data = data.ffill()

# Kapanış fiyatını hedef olarak kullanıyoruz ve ölçekleme yapıyoruz.
close_scaler = MinMaxScaler(feature_range=(0, 1))
data["Close_Scaled"] = close_scaler.fit_transform(data[["Close"]])

# 2. LAG (GEÇİKME) ÖZELLİKLERİNİN OLUŞTURULMASI
def create_lag_features(df, column, lags):
    """
    Belirtilen sütun için 'lags' kadar gecikme özelliği oluşturur.
    Örneğin, lags=60 ise lag_1, lag_2, ... lag_60 sütunlarını oluşturur.
    """
    df_lag = pd.DataFrame()
    for lag in range(1, lags+1):
        df_lag[f"lag_{lag}"] = df[column].shift(lag)
    return df_lag

lags = 60
lag_features = create_lag_features(data, "Close_Scaled", lags)

# Hedef, mevcut günün Close_Scaled değeri
target = data["Close_Scaled"]

# Lag özellikleri ve hedefi birleştirip NaN içeren satırları kaldırıyoruz.
df_model = pd.concat([lag_features, target], axis=1).dropna()
print("Model veri seti boyutu:", df_model.shape)

# 3. MODEL VERİSİNİN HAZIRLANMASI
# Özellikler (X) ve hedef (y) ayrılıyor.
X = df_model.drop(columns=["Close_Scaled"]).values
y = df_model["Close_Scaled"].values

# Zaman serisinin sırasını bozmamak için eğitim ve test verilerini sıralı ayırıyoruz.
train_size = int(0.8 * len(df_model))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 4. XGBOOST MODELİNİN EĞİTİLMESİ
model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=500,
    max_depth=5,
    learning_rate=0.01,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    early_stopping_rounds=50  # Buraya taşındı
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=True
)

# 5. TEST VE PERFORMANS DEĞERLENDİRMESİ
# Test verisi üzerinde tahmin yapıyoruz.
y_pred = model.predict(X_test)

# Tahminleri ve gerçek hedef değerleri orijinal ölçeğe geri döndürüyoruz.
y_pred_price = close_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
y_test_price = close_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# R^2 ve MAE hesaplanıyor.
r2 = r2_score(y_test_price, y_pred_price)
mae = mean_absolute_error(y_test_price, y_pred_price)
print(f"R^2 Skoru: {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")

# Gerçek ve tahmin edilen fiyatları karşılaştıran grafik çizimi.
plt.figure(figsize=(14,6))
plt.plot(y_test_price, label="Gerçek Fiyat")
plt.plot(y_pred_price, label="Tahmin Edilen Fiyat")
plt.title("XGBoost ile Kapanış Fiyatı Tahmini")
plt.xlabel("Gün")
plt.ylabel("Fiyat")
plt.legend()
plt.show()

# 6. BİR SONRAKİ GÜN TAHMİNİ
# Son 60 günlük 'Close_Scaled' veriyi alıp, bir sonraki gün için tahmin yapıyoruz.
last_lags = data["Close_Scaled"].iloc[-lags:].values.reshape(1, -1)
next_day_pred_scaled = model.predict(last_lags)
next_day_pred_price = close_scaler.inverse_transform(next_day_pred_scaled.reshape(-1, 1)).flatten()[0]
print(f"Bir Sonraki Gün Tahmini: {next_day_pred_price:.2f}")

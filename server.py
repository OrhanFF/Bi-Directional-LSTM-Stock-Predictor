from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import joblib
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

app = Flask(__name__)
CORS(app)

# --- AYARLAR ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'daily_stock_prices_with_technical_indicators.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'stock_model_advanced.h5')
SCALER_FILE = os.path.join(BASE_DIR, 'scalers_advanced.pkl')

def format_market_cap(value):
    if value is None: return "N/A"
    if value >= 1e12: return f"{value/1e12:.2f}T $"
    elif value >= 1e9: return f"{value/1e9:.2f}B $"
    elif value >= 1e6: return f"{value/1e6:.2f}M $"
    return f"{value} $"

def train_or_load_model():
    # 1. Veri Kontrolü
    if not os.path.exists(DATA_FILE):
        return None, None, None, {"error": "Veri dosyası yok. Önce fetch scriptini çalıştır."}

    df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
    
    # --- TÜM ÖZELLİKLER (YENİLERİ EKLEDİK) ---
    all_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',           # Temel
        'SMA', 'RSI', 'Real Upper Band', 'Real Middle Band', 'Real Lower Band', # Teknik
        'MACD', 'MACD_Hist', 'MACD_Signal', 'Stoch SlowK', 'Stoch SlowD',       # Teknik
        'SP500_Close',                                      # YENİ: S&P 500
        'totalAssets', 'totalLiabilities',                  # YENİ: Bilanço
        'Faiz', 'Enflasyon', 'Gayri Safi Yurtiçi Hasıla', 'Korku Endeksi' # Makro
    ]
    
    # Sadece dosyada gerçekten var olanları seç
    features = [col for col in all_features if col in df.columns]
    
    if not features or 'Close' not in features:
        return None, None, None, {"error": "Eksik veri sütunları."}

    data = df[features].values
    
    # 2. Model ve Scaler Yönetimi
    # Eğer model dosyası varsa ve özellikleri uyumluysa yükle, yoksa yeniden eğit
    # Not: Yeni özellik eklediğimiz için ESKİ MODELİ SİLMEN GEREKECEK
    if os.path.exists(SCALER_FILE) and os.path.exists(MODEL_FILE):
        try:
            print("💾 Kayıtlı model deneniyor...")
            scalers = joblib.load(SCALER_FILE)
            scaler = scalers['scaler']
            close_scaler = scalers['close_scaler']
            # Boyut kontrolü yapılabilir ama basitlik için direkt deniyoruz
            scaled_data = scaler.transform(data)
            model = load_model(MODEL_FILE)
        except:
            print("⚠️ Model uyumsuz (Yeni veri eklendi). Yeniden eğitiliyor...")
            return train_new_model(df, features, data)
    else:
        return train_new_model(df, features, data)

    return model, scaled_data, close_scaler, None

def train_new_model(df, features, data):
    print("🚀 Model S&P500 ve Bilanço verileriyle SIFIRDAN eğitiliyor...")
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    close_idx = features.index('Close')
    close_scaler = MinMaxScaler(feature_range=(0, 1))
    close_scaler.fit(df[['Close']])
    
    time_step = 60
    X, y = [], []
    for i in range(time_step, len(scaled_data)):
        X.append(scaled_data[i-time_step:i])
        y.append(scaled_data[i, close_idx])
    X, y = np.array(X), np.array(y)
    
    # Model Mimarisi (Bi-Directional)
    model = Sequential()
    model.add(Bidirectional(LSTM(units=100, return_sequences=True), input_shape=(X.shape[1], X.shape[2])))
    model.add(Dropout(0.3))
    model.add(Bidirectional(LSTM(units=100, return_sequences=False)))
    model.add(Dropout(0.3))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=0.0001)
    
    model.fit(X, y, batch_size=32, epochs=60, verbose=1, callbacks=[early_stop, reduce_lr])
    
    model.save(MODEL_FILE)
    joblib.dump({'scaler': scaler, 'close_scaler': close_scaler}, SCALER_FILE)
    print("✅ Yeni Model Kaydedildi.")
    
    return model, scaled_data, close_scaler, None

def get_prediction():
    # Hisse Bilgileri
    try:
        stock = yf.Ticker("TSLA")
        info = stock.info
        extra_info = {
            "name": info.get("longName", "Tesla Inc."),
            "sector": info.get("sector", "Teknoloji"),
            "market_cap": format_market_cap(info.get("marketCap", 0)),
            "pe_ratio": round(info.get("trailingPE", 0), 2) if info.get("trailingPE") else "N/A",
            "high_52": info.get("fiftyTwoWeekHigh", 0),
            "low_52": info.get("fiftyTwoWeekLow", 0),
            "volume": f"{info.get('volume', 0):,}"
        }
    except:
        extra_info = {"name": "TSLA", "sector": "-", "market_cap": "-", "pe_ratio": "-", "high_52": "-", "low_52": "-", "volume": "-"}

    model, scaled_data, close_scaler, error = train_or_load_model()
    
    if error: return error
    
    time_step = 60
    last_60_days = scaled_data[-time_step:].reshape(1, time_step, scaled_data.shape[2])
    
    pred_scaled = model.predict(last_60_days)
    pred_price = close_scaler.inverse_transform(pred_scaled)[0][0]
    
    df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
    
    return {
        "date": df.index[-1].strftime('%Y-%m-%d'),
        "last_price": float(df['Close'].iloc[-1]),
        "predicted_price": float(pred_price),
        "historical_dates": df.tail(30).index.strftime('%Y-%m-%d').tolist(),
        "historical_prices": df.tail(30)['Close'].tolist(),
        "extra_info": extra_info
    }

@app.route('/predict', methods=['GET'])
def predict():
    return jsonify(get_prediction())

if __name__ == '__main__':
    app.run(port=8080, debug=True)
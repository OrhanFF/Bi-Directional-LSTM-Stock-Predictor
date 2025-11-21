import requests
import pandas as pd
import numpy as np
import yfinance as yf
import os
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()

# --- AYARLAR ---
API_KEY = os.getenv("ALPHA_VANTAGE_KEY") 
FRED_API_KEY = os.getenv("FRED_API_KEY")
SYMBOL = "TSLA"

# --- 1. HİSSE FİYATLARINI AL (TSLA) ---
def get_daily_stock_data(symbol):
    url = f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&apikey={API_KEY}&outputsize=full"
    r = requests.get(url).json()
    if "Time Series (Daily)" not in r: return pd.DataFrame()
    
    df = pd.DataFrame.from_dict(r["Time Series (Daily)"], orient="index")
    df = df.rename(columns={"1. open": "Open", "2. high": "High", "3. low": "Low", "4. close": "Close", "5. volume": "Volume"})
    df.index = pd.to_datetime(df.index)
    return df.sort_index().apply(pd.to_numeric)

# --- 2. TEKNİK İNDİKATÖRLERİ AL ---
def get_technical_indicators(symbol):
    indicators = {}
    # SMA, RSI, MACD, BBANDS çekiyoruz
    for func in ["SMA", "RSI", "MACD", "BBANDS", "STOCH"]:
        url = f"https://www.alphavantage.co/query?function={func}&symbol={symbol}&interval=daily&time_period=14&series_type=close&apikey={API_KEY}"
        if func == "BBANDS": url += "&nbdevup=2&nbdevdn=2"
        
        data = requests.get(url).json()
        key = f"Technical Analysis: {func}"
        if key in data:
            df = pd.DataFrame.from_dict(data[key], orient="index").apply(pd.to_numeric)
            # Sütun isimlerini düzeltme
            if func == "SMA": df.rename(columns={"SMA": "SMA"}, inplace=True)
            if func == "RSI": df.rename(columns={"RSI": "RSI"}, inplace=True)
            indicators[func] = df
            
    if indicators:
        return pd.concat(indicators.values(), axis=1)
    return pd.DataFrame()

# --- 3. MAKRO EKONOMİK VERİLER (FRED) ---
def get_macro_data():
    base_url = 'https://api.stlouisfed.org/fred/series/observations'
    # Senin kodundaki seriler
    series = {
        'FEDFUNDS': 'Faiz',
        'PCEPI': 'Enflasyon',
        'GDP': 'Gayri Safi Yurtiçi Hasıla',
        'VIXCLS': 'Korku Endeksi'
    }
    
    dfs = []
    for code, name in series.items():
        params = {'api_key': FRED_API_KEY, 'series_id': code, 'file_type': 'json'}
        if code == 'GDP': params['frequency'] = 'q' # Çeyreklik
        
        data = requests.get(base_url, params=params).json()
        if 'observations' in data:
            df = pd.DataFrame(data['observations'])[['date', 'value']]
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            df.rename(columns={'value': name}, inplace=True)
            df[name] = pd.to_numeric(df[name], errors='coerce')
            dfs.append(df)
    
    if dfs:
        macro_df = pd.concat(dfs, axis=1)
        return macro_df.resample('D').ffill() # Günlüğe çevir ve doldur
    return pd.DataFrame()

# --- 4. S&P 500 VERİSİ (SENİN KODUNDAN ENTEGRE EDİLDİ) ---
def get_sp500_data():
    print("S&P 500 verisi çekiliyor...")
    sp500 = yf.Ticker("^GSPC")
    # Senin kodundaki gibi 'period=max'
    df = sp500.history(period="max")
    # Karışıklık olmasın diye ismini değiştiriyoruz
    df = df[['Close']].rename(columns={'Close': 'SP500_Close'})
    df.index = df.index.tz_localize(None) 
    return df

# --- 5. BİLANÇO VERİLERİ (SENİN KODUNDAN ENTEGRE EDİLDİ) ---
def get_balance_sheet(symbol):
    print(f"{symbol} Bilanço verileri çekiliyor...")
    url = f"https://www.alphavantage.co/query?function=BALANCE_SHEET&symbol={symbol}&apikey={API_KEY}"
    data = requests.get(url).json()
    
    if "annualReports" in data:
        reports = data["annualReports"]
        df = pd.DataFrame(reports)
        df['fiscalDateEnding'] = pd.to_datetime(df['fiscalDateEnding'])
        df.set_index('fiscalDateEnding', inplace=True)
        
        # Model için en önemli verileri seçelim
        cols = ['totalAssets', 'totalLiabilities', 'commonStockSharesOutstanding']
        # Sütunlar varsa seç, yoksa hata vermesin
        existing_cols = [c for c in cols if c in df.columns]
        df = df[existing_cols].apply(pd.to_numeric, errors='coerce')
        
        # Yıllık veriyi günlüğe yaymamız lazım (Bir sonraki rapora kadar aynı kalır)
        df = df.resample('D').ffill()
        return df
    return pd.DataFrame()


# --- ANA ÇALIŞTIRMA ---
print(f"--- {SYMBOL} İÇİN DEV VERİ SETİ OLUŞTURULUYOR ---")

# 1. Verileri Ayrı Ayrı Çek
stock_data = get_daily_stock_data(SYMBOL)
tech_data = get_technical_indicators(SYMBOL)
macro_data = get_macro_data()
sp500_data = get_sp500_data()
balance_data = get_balance_sheet(SYMBOL)

# 2. Hepsini Birleştir (Join/Concat)
print("Veriler birleştiriliyor...")
# Ana tablomuz hisse fiyatları
full_data = stock_data.join([tech_data, sp500_data, balance_data], how='left')

# Makro veriyi ekle
full_data = full_data.join(macro_data, how='left')

# 3. Temizlik (Forward Fill: Eksik günleri önceki günden tamamla)
full_data = full_data.ffill()
full_data.dropna(inplace=True) # En baştaki boşlukları at

# 4. Kaydet
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
OUTPUT_FILE = os.path.join(DATA_DIR, "daily_stock_prices_with_technical_indicators.csv")

full_data.to_csv(OUTPUT_FILE)
print(f"✅ BAŞARILI! Tüm veriler birleştirildi ve kaydedildi:\n{OUTPUT_FILE}")
print(f"Tablo Boyutu: {full_data.shape}")
print("Sütunlar:", full_data.columns.tolist())
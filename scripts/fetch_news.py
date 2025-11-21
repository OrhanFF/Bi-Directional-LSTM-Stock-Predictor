# -*- coding: utf-8 -*-
"""
Created on Wed Jan  1 14:39:58 2025

@author: orhnf
"""

import requests
import json

# Alpha Vantage API anahtarınız
API_KEY = '8RD9C1B7FCG34ALS'
BASE_URL = 'https://www.alphavantage.co/query?function=NEWS_SENTIMENT'

# Hisse senedi sembolü (örneğin 'AAPL' veya 'GOOGL')
ticker = 'TSLA'

# API URL oluşturuluyor
url = f'{BASE_URL}&tickers={ticker}&apikey={API_KEY}'

# API'ye istek yapılıyor
response = requests.get(url)

# Yanıt başarılıysa, veriyi işleyelim
if response.status_code == 200:
    news_data = response.json()
    
    # API yanıtını kontrol etmek için tam yanıtı yazdıralım
    print(json.dumps(news_data, indent=4))
    
    # Haberler var mı diye kontrol ediyoruz
    if 'items' in news_data:
        print(f"{ticker} Hissesi için Son Haberler:")
        for item in news_data['items']:
            # Her bir haber öğesinin doğru şekilde işlenmesini sağlamak
            if isinstance(item, dict):  # Eğer öğe bir dict (sözlük) ise
                title = item.get('title', 'Başlık Bulunamadı')
                url = item.get('url', '#')
                sentiment = item.get('sentiment', 'Bilinmiyor')
                time_published = item.get('time_published', 'Tarih Bulunamadı')
                
                print(f"\nBaşlık: {title}")
                print(f"Zaman: {time_published}")
                print(f"Duyarlılık: {sentiment}")
                print(f"Haber Linki: {url}")
            else:
                print("Beklenmeyen veri formatı:", item)
    else:
        print("Haber bulunamadı.")
else:
    print("API isteği başarısız oldu.")
























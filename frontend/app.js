// Portu 8080 yaptık
const API_URL = "http://127.0.0.1:8080/predict";
let myChart = null; // Grafik nesnesini tutmak için değişken

async function searchStock() {
    const resultDiv = document.getElementById("stockResult");
    const container = document.querySelector(".container");
    const chartBox = document.getElementById("chartBox");
    const balanceBox = document.getElementById("balanceBox"); 

    // Kutuları görünür yap
    container.style.display = "grid";
    chartBox.style.display = "block"; 
    
    // Bilanço kutusunu şimdilik gizliyoruz (API'den gelmiyor)
    balanceBox.style.display = "none";

    // Yükleniyor animasyonu
    resultDiv.innerHTML = `
        <div style="text-align: center; padding: 20px;">
            <p style="font-size: 1.2em;">Yapay Zeka Analiz Yapıyor...</p>
            <div style="margin: 10px auto; width: 30px; height: 30px; border: 4px solid #f3f3f3; border-top: 4px solid #3498db; border-radius: 50%; animation: spin 1s linear infinite;"></div>
            <style>@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }</style>
        </div>
    `;

    try {
        // Python sunucusuna (server.py) istek at
        const response = await fetch(API_URL);

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        if (data.error) {
            resultDiv.innerHTML = `<p style="color: red; text-align: center;">Hata: ${data.error}</p>`;
            return;
        }

        // Gelen verileri değişkenlere ata
        const lastPrice = parseFloat(data.last_price).toFixed(2);
        const predPrice = parseFloat(data.predicted_price).toFixed(2);
        const date = data.date;
        
        const historyDates = data.historical_dates;
        const historyPrices = data.historical_prices;

        // Yüzdelik değişimi hesapla
        const change = ((predPrice - lastPrice) / lastPrice) * 100;
        const changeColor = change >= 0 ? "#4CAF50" : "#FF5722"; // Yeşil veya Kırmızı
        const changeSign = change >= 0 ? "+" : "";

        // 1. METİN SONUÇLARI GÖSTER (HTML)
        resultDiv.innerHTML = `
            <div style="text-align: center;">
                <h3 style="margin-bottom: 5px;">TSLA Analiz Raporu</h3>
                <p style="font-size: 0.9em; color: #bbb;">Son Veri: ${date}</p>
                
                <div style="display: flex; justify-content: space-around; margin-top: 20px; align-items: center;">
                    <!-- Sol Taraf: Gerçek Fiyat -->
                    <div>
                        <p style="margin:0; color: #aaa; font-size: 0.9em;">Kapanış</p>
                        <p style="font-size: 1.4em; font-weight: bold; margin: 5px 0; color: white;">$${lastPrice}</p>
                    </div>

                    <!-- Ok İşareti -->
                    <div style="font-size: 1.5em; color: #aaa;">➔</div>

                    <!-- Sağ Taraf: Tahmin -->
                    <div style="border: 2px solid ${changeColor}; padding: 15px; border-radius: 12px; background-color: rgba(255,255,255,0.05); min-width: 120px;">
                        <p style="margin:0; color: ${changeColor}; font-weight: bold; font-size: 0.9em;">Yapay Zeka</p>
                        <p style="font-size: 1.8em; font-weight: bold; margin: 5px 0; color: ${changeColor};">
                            $${predPrice}
                        </p>
                        <p style="margin:0; font-size: 0.8em; color: ${changeColor};">
                            (${changeSign}${change.toFixed(2)}%)
                        </p>
                    </div>
                </div>
                 <p style="margin-top: 20px; font-size: 0.8em; color: #666;">*Model: LSTM (Long Short-Term Memory)</p>
            </div>
        `;

        // 2. GRAFİĞİ ÇİZ (Chart.js)
        renderChart(historyDates, historyPrices, predPrice);

    } catch (error) {
        console.error("Bağlantı Hatası:", error);
        resultDiv.innerHTML = `
            <div style="color: #ff6b6b; text-align: center; padding: 20px;">
                <p><strong>Sunucu Bağlantı Hatası</strong></p>
                <p style="font-size: 0.8em;">Lütfen 'server.py' dosyasının çalıştığından emin olun.</p>
            </div>
        `;
    }
}

function renderChart(dates, prices, predictedPrice) {
    const ctx = document.getElementById('stockChart').getContext('2d');
    
    // Eğer eski grafik varsa temizle
    if (myChart) {
        myChart.destroy();
    }

    // Grafiğe "TAHMİN" noktasını ekle
    const plotLabels = [...dates, "TAHMİN"];
    const plotData = [...prices, predictedPrice];

    // Son nokta (tahmin) için renk ayarı (Turuncu yapalım)
    const pointColors = plotData.map((val, index) => 
        index === plotData.length - 1 ? '#FF5722' : '#007bff'
    );
    
    const pointRadiuses = plotData.map((val, index) => 
        index === plotData.length - 1 ? 6 : 3 
    );

    myChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: plotLabels,
            datasets: [{
                label: 'Hisse Fiyatı ($)',
                data: plotData,
                borderColor: '#007bff',
                backgroundColor: 'rgba(0, 123, 255, 0.1)',
                borderWidth: 2,
                pointBackgroundColor: pointColors,
                pointRadius: pointRadiuses,
                tension: 0.3,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: 'white' }
                }
            },
            scales: {
                x: {
                    ticks: { color: '#ccc' },
                    grid: { color: 'rgba(255,255,255,0.1)' }
                },
                y: {
                    ticks: { color: '#ccc' },
                    grid: { color: 'rgba(255,255,255,0.1)' }
                }
            }
        }
    });
}
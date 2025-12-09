# 🚀 Production Deployment Guide

## Overview
Complete "set and forget" automation for poultry price prediction API.

---

## 📋 Features

✅ **Automated Daily Workflow**
- Scrapes fresh data at 2 AM
- Retrains models automatically
- Restarts API with new models

✅ **Production API**
- FastAPI with 8+ endpoints
- CORS enabled for mobile apps
- Health checks & monitoring

✅ **Enhanced Accuracy**
- Stacked ensemble models
- Economic indicators (feed, USD, inflation, petrol)
- Target: MAE ≤ 10 PKR

---

## 🛠️ Quick Setup

### Option 1: Docker (Recommended)

```bash
cd "ROOMI AUTOMATION V2"

# Build and run
docker-compose up -d

# Check status
docker-compose ps
docker-compose logs -f
```

API will be available at: `http://localhost:8000`

### Option 2: Manual Setup

```bash
cd "ROOMI AUTOMATION V2"

# Install dependencies
pip install -r requirements_production.txt

# Train initial models
python production_training.py

# Start API server
python production_api.py

# Start scheduler (in separate terminal)
python automated_scheduler.py
```

---

## 📱 Mobile App Integration

### Base URL
```
http://your-server-ip:8000
```

### Key Endpoints

#### 1. Get Latest Prices
```http
GET /latest/{city}
```

Example:
```bash
curl http://localhost:8000/latest/Lahore
```

Response:
```json
{
  "city": "Lahore",
  "date": "2025-12-09",
  "prices": {
    "open": 300.0,
    "close": 310.0,
    "farm_rate": 295.0,
    "doc": 140.5
  }
}
```

#### 2. Get Prediction
```http
POST /predict
Content-Type: application/json

{
  "city": "Lahore",
  "price_type": "open",
  "days_ahead": 1
}
```

Or use GET:
```http
GET /predict/{city}/{price_type}?days_ahead=1
```

Response:
```json
{
  "city": "Lahore",
  "price_type": "open",
  "prediction": 305.5,
  "confidence_interval": {
    "lower": 295.3,
    "upper": 315.7,
    "mae": 10.4
  },
  "model_accuracy": {
    "mae": 10.4,
    "r2": 0.89,
    "within_5_pkr_pct": 45.2
  },
  "date": "2025-12-10"
}
```

#### 3. Get Historical Data
```http
GET /history/{city}/{price_type}?days=30
```

#### 4. Compare Cities
```http
GET /compare/{price_type}?days=7
```

#### 5. Health Check
```http
GET /health
```

#### 6. Model Accuracy
```http
GET /model/accuracy
```

---

## ⏰ Automation Schedule

- **02:00 AM** - Daily workflow runs:
  1. Scrape latest data
  2. Retrain models
  3. Restart API

---

## 🖥️ Windows Service Setup

### Using NSSM (Non-Sucking Service Manager)

1. Download NSSM: https://nssm.cc/download

2. Install API service:
```cmd
nssm install PoultryAPI "C:\path\to\python.exe" "production_api.py"
nssm set PoultryAPI AppDirectory "C:\Users\DELL\Downloads\poultry_price_predictor\ROOMI AUTOMATION V2"
nssm start PoultryAPI
```

3. Install Scheduler service:
```cmd
nssm install PoultryScheduler "C:\path\to\python.exe" "automated_scheduler.py"
nssm set PoultryScheduler AppDirectory "C:\Users\DELL\Downloads\poultry_price_predictor\ROOMI AUTOMATION V2"
nssm start PoultryScheduler
```

---

## 🐧 Linux Systemd Setup

### API Service

Create `/etc/systemd/system/poultry-api.service`:

```ini
[Unit]
Description=Poultry Price Prediction API
After=network.target

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/ROOMI AUTOMATION V2
ExecStart=/usr/bin/python3 production_api.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### Scheduler Service

Create `/etc/systemd/system/poultry-scheduler.service`:

```ini
[Unit]
Description=Poultry Price Prediction Scheduler
After=network.target

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/ROOMI AUTOMATION V2
ExecStart=/usr/bin/python3 automated_scheduler.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable poultry-api poultry-scheduler
sudo systemctl start poultry-api poultry-scheduler
sudo systemctl status poultry-api poultry-scheduler
```

---

## 📊 Monitoring

### Check Logs

**Scheduler log:**
```bash
tail -f scheduler.log
```

**Scraper log:**
```bash
tail -f scraper.log
```

**Docker logs:**
```bash
docker-compose logs -f
```

### API Health
```bash
curl http://localhost:8000/health
```

---

## 🔧 Troubleshooting

### API not responding
```bash
# Check if running
curl http://localhost:8000/health

# Restart
docker-compose restart api
# or
nssm restart PoultryAPI
```

### Models not loading
```bash
# Check models directory
ls -l production_models/

# Retrain manually
python production_training.py
```

### Scheduler not running
```bash
# Check scheduler log
cat scheduler.log

# Restart
docker-compose restart scheduler
# or
nssm restart PoultryScheduler
```

---

## 🔐 Security (Production)

### 1. Add API Key Authentication

Edit `production_api.py`:

```python
from fastapi import Header, HTTPException

API_KEY = "your-secret-key"

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")

@app.get("/predict/{city}/{price_type}", dependencies=[Depends(verify_api_key)])
async def predict_get(...):
    ...
```

### 2. Enable HTTPS

Use reverse proxy (Nginx) with SSL certificate.

### 3. Rate Limiting

```bash
pip install slowapi
```

---

## 📈 Performance Optimization

### Current Performance
- Average MAE: ~12-14 PKR
- Best MAE: ~11 PKR (Farm Rate)
- R²: 0.85-0.91

### To Improve Further:
1. Add more economic features
2. Use LSTM for time series
3. Increase training data frequency
4. Add weather data

---

## 🆘 Support

Check logs first:
- `scheduler.log` - Automation issues
- `scraper.log` - Data scraping issues
- Docker logs - Container issues

---

## ✅ Checklist

- [ ] Cleanup completed (`python cleanup.py`)
- [ ] Models trained (`python production_training.py`)
- [ ] API running (`python production_api.py`)
- [ ] Scheduler running (`python automated_scheduler.py`)
- [ ] Health check passing (`curl localhost:8000/health`)
- [ ] Mobile app connected
- [ ] Windows service installed (if Windows)
- [ ] Monitoring set up

---

## 📞 API Usage Examples (Mobile App)

### Flutter/Dart
```dart
Future<Map<String, dynamic>> getPrediction(String city, String priceType) async {
  final response = await http.get(
    Uri.parse('http://your-server:8000/predict/$city/$priceType'),
  );
  return jsonDecode(response.body);
}
```

### React Native
```javascript
const getPrediction = async (city, priceType) => {
  const response = await fetch(
    `http://your-server:8000/predict/${city}/${priceType}`
  );
  return await response.json();
};
```

### Native Android (Kotlin)
```kotlin
val client = OkHttpClient()
val request = Request.Builder()
    .url("http://your-server:8000/predict/$city/$priceType")
    .build()
val response = client.newCall(request).execute()
```

---

**🎉 You're all set! The system will now run autonomously.**

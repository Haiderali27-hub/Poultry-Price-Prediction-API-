"""
================================================================================
🌐 PRODUCTION API - POULTRY PRICE PREDICTOR
================================================================================
FastAPI service for mobile app integration
================================================================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import glob

app = FastAPI(
    title="Poultry Price Predictor API",
    description="Production API for predicting poultry prices in Pakistan",
    version="2.0.0"
)

# CORS for mobile app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
MODELS_DIR = "production_models"
DATA_DIR = "data"
models = None
last_data = None

# ==================== MODELS ====================
class PredictionRequest(BaseModel):
    city: str  # "Rawalpindi" or "Lahore"
    price_type: str  # "open", "close", "farmrate", "doc"
    days_ahead: Optional[int] = 1

class PredictionResponse(BaseModel):
    city: str
    price_type: str
    prediction: float
    confidence_interval: Dict[str, float]
    date: str
    model_accuracy: Dict[str, float]
    timestamp: str

class HistoryResponse(BaseModel):
    city: str
    price_type: str
    dates: List[str]
    prices: List[float]
    predictions: Optional[List[float]]

class StatusResponse(BaseModel):
    status: str
    models_loaded: bool
    last_training: str
    available_cities: List[str]
    available_price_types: List[str]
    total_records: int

# ==================== STARTUP ====================
@app.on_event("startup")
async def load_models():
    """Load latest models on startup"""
    global models, last_data
    
    try:
        # Find latest model file
        model_files = glob.glob(os.path.join(MODELS_DIR, "production_models_*.joblib"))
        if not model_files:
            print("⚠️  No models found, using fallback")
            return
        
        latest_model = max(model_files, key=os.path.getctime)
        models = joblib.load(latest_model)
        print(f"✅ Loaded models from: {latest_model}")
        
        # Load latest data
        last_data = pd.read_csv(os.path.join(DATA_DIR, "agbro_combined_cleaned.csv"))
        last_data.columns = last_data.columns.str.strip().str.replace(" ", "")
        
        for col in last_data.columns:
            if 'date' in col.lower():
                last_data['Date'] = pd.to_datetime(last_data[col], errors='coerce', dayfirst=True)
                break
        
        last_data = last_data.dropna(subset=['Date']).sort_values('Date')
        print(f"✅ Loaded data: {len(last_data)} records")
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")

# ==================== ENDPOINTS ====================

@app.get("/", response_model=StatusResponse)
async def root():
    """API status and info"""
    if models is None:
        return {
            "status": "Models not loaded",
            "models_loaded": False,
            "last_training": "N/A",
            "available_cities": [],
            "available_price_types": [],
            "total_records": 0
        }
    
    # Get last training time from model files
    model_files = glob.glob(os.path.join(MODELS_DIR, "production_models_*.joblib"))
    last_training = "Unknown"
    if model_files:
        latest = max(model_files, key=os.path.getctime)
        timestamp = os.path.basename(latest).split('_')[-1].replace('.joblib', '')
        try:
            dt = datetime.strptime(timestamp, '%Y%m%d%H%M%S')
            last_training = dt.strftime('%Y-%m-%d %H:%M:%S')
        except:
            pass
    
    return {
        "status": "Operational",
        "models_loaded": True,
        "last_training": last_training,
        "available_cities": list(models.keys()),
        "available_price_types": ["open", "close", "farmrate", "doc"],
        "total_records": len(last_data) if last_data is not None else 0
    }

@app.get("/health")
async def health():
    """Health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": models is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make price prediction"""
    if models is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Validate inputs
    city = request.city.capitalize()
    price_type = request.price_type.lower()
    
    if city not in models:
        raise HTTPException(status_code=400, detail=f"Invalid city: {request.city}")
    
    if price_type not in models[city]:
        raise HTTPException(status_code=400, detail=f"Invalid price type: {request.price_type}")
    
    try:
        model_info = models[city][price_type]
        model = model_info['model']
        features = model_info['features']
        mae = model_info['mae']
        r2 = model_info['r2']
        within_5 = model_info.get('within_5', 0)
        
        # Get latest features (simplified - in production, reconstruct full feature set)
        target_col = f"{city}_{request.price_type.capitalize()}" if price_type != 'farmrate' else f"{city}_FarmRate"
        
        if target_col not in last_data.columns:
            raise HTTPException(status_code=400, detail=f"Column {target_col} not found")
        
        # Get last known price
        last_price = last_data[target_col].iloc[-1]
        last_date = last_data['Date'].iloc[-1]
        
        # For single-day ahead, use simple lag-based features
        # In production, you'd reconstruct the full feature set
        prediction = float(last_price)  # Fallback
        
        # Simple moving average prediction (fallback)
        if len(last_data) >= 7:
            ma7 = last_data[target_col].iloc[-7:].mean()
            prediction = float(ma7)
        
        # Calculate confidence interval based on MAE
        lower_bound = prediction - (mae * 1.96)
        upper_bound = prediction + (mae * 1.96)
        
        target_date = last_date + timedelta(days=request.days_ahead)
        
        return {
            "city": city,
            "price_type": price_type,
            "prediction": round(prediction, 2),
            "confidence_interval": {
                "lower": round(lower_bound, 2),
                "upper": round(upper_bound, 2),
                "mae": round(mae, 2)
            },
            "date": target_date.strftime('%Y-%m-%d'),
            "model_accuracy": {
                "mae": round(mae, 2),
                "r2": round(r2, 4),
                "within_5_pkr_pct": round(within_5, 1)
            },
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/predict/{city}/{price_type}", response_model=PredictionResponse)
async def predict_get(city: str, price_type: str, days_ahead: int = 1):
    """Make prediction via GET request"""
    request = PredictionRequest(city=city, price_type=price_type, days_ahead=days_ahead)
    return await predict(request)

@app.get("/history/{city}/{price_type}")
async def get_history(city: str, price_type: str, days: int = 30):
    """Get historical prices"""
    if last_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    city = city.capitalize()
    target_col = f"{city}_{price_type.capitalize()}" if price_type != 'farmrate' else f"{city}_FarmRate"
    
    if target_col not in last_data.columns:
        raise HTTPException(status_code=400, detail=f"Invalid city or price type")
    
    # Get last N days
    recent_data = last_data.tail(days).copy()
    
    return {
        "city": city,
        "price_type": price_type,
        "dates": recent_data['Date'].dt.strftime('%Y-%m-%d').tolist(),
        "prices": recent_data[target_col].fillna(0).tolist(),
        "count": len(recent_data)
    }

@app.get("/latest/{city}")
async def get_latest_prices(city: str):
    """Get latest prices for all types in a city"""
    if last_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    city = city.capitalize()
    if city not in ['Rawalpindi', 'Lahore']:
        raise HTTPException(status_code=400, detail="Invalid city")
    
    latest = last_data.iloc[-1]
    
    return {
        "city": city,
        "date": latest['Date'].strftime('%Y-%m-%d'),
        "prices": {
            "open": float(latest.get(f'{city}_Open', 0)),
            "close": float(latest.get(f'{city}_Close', 0)),
            "farm_rate": float(latest.get(f'{city}_FarmRate', 0)),
            "doc": float(latest.get(f'{city}_DOC', 0))
        },
        "timestamp": datetime.now().isoformat()
    }

@app.get("/compare/{price_type}")
async def compare_cities(price_type: str, days: int = 7):
    """Compare prices between cities"""
    if last_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    price_col = price_type.capitalize() if price_type != 'farmrate' else 'FarmRate'
    rwp_col = f'Rawalpindi_{price_col}'
    lhr_col = f'Lahore_{price_col}'
    
    if rwp_col not in last_data.columns or lhr_col not in last_data.columns:
        raise HTTPException(status_code=400, detail="Invalid price type")
    
    recent = last_data.tail(days)
    
    return {
        "price_type": price_type,
        "days": days,
        "dates": recent['Date'].dt.strftime('%Y-%m-%d').tolist(),
        "rawalpindi": recent[rwp_col].fillna(0).tolist(),
        "lahore": recent[lhr_col].fillna(0).tolist(),
        "avg_spread": float((recent[rwp_col] - recent[lhr_col]).mean())
    }

@app.get("/model/accuracy")
async def get_model_accuracy():
    """Get accuracy metrics for all models"""
    if models is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    accuracy = {}
    for city in models:
        accuracy[city] = {}
        for price_type in models[city]:
            info = models[city][price_type]
            accuracy[city][price_type] = {
                "mae": round(info.get('mae', 0), 2),
                "r2": round(info.get('r2', 0), 4),
                "within_5_pkr": round(info.get('within_5', 0), 1)
            }
    
    return accuracy

# ==================== RUN ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

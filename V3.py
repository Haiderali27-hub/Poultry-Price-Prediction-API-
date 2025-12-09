"""
================================================================================
🎯 POULTRY PRICE PREDICTOR - ULTIMATE FIXED VERSION
================================================================================
بس یہ کوڈ چلاؤ، سارے مسائل حل ہو جائیں گے!
================================================================================
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

print("="*80)
print("🎯 POULTRY PRICE PREDICTOR - ULTIMATE FIXED VERSION")
print("="*80)

# ==================== CONFIGURATION ====================
DATA_DIR = "data"
MODELS_DIR = "fixed_models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ==================== LOAD DATA - SIMPLIFIED ====================
def load_data():
    """صرف ضروری ڈیٹا لوڈ کریں"""
    print("\n📊 LOADING DATA...")
    
    try:
        # Poultry data
        df = pd.read_csv(os.path.join(DATA_DIR, "agbro_combined_cleaned.csv"))
        df.columns = df.columns.str.strip().str.replace(" ", "")
        
        # Find date column
        for col in df.columns:
            if 'date' in col.lower():
                df['Date'] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)
                break
        
        df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
        
        # Clean numeric columns
        for city in ['Rawalpindi', 'Lahore']:
            for pt in ['Open', 'Close', 'FarmRate', 'DOC']:
                col = f'{city}_{pt}'
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Forward fill
        df = df.ffill().bfill()
        
        print(f"✅ Loaded {len(df)} poultry records")
        return df
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# ==================== CORRECT FEATURE ENGINEERING ====================
def create_smart_features(df, city, price_type):
    """صحیح فیچرز بنائیں"""
    
    target_col = f'{city}_{price_type}'
    if target_col not in df.columns:
        return None
    
    # Start with basics
    features_df = pd.DataFrame()
    features_df['target'] = df[target_col]
    
    # CRITICAL: Only use PAST data (no look-ahead bias)
    for lag in [1, 2, 3, 5, 7]:
        features_df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Moving averages
    for window in [3, 5, 7]:
        features_df[f'ma_{window}'] = df[target_col].rolling(window, min_periods=1).mean().shift(1)
    
    # Day of week effect
    features_df['day_of_week'] = df['Date'].dt.dayofweek
    features_df['is_monday'] = (df['Date'].dt.dayofweek == 0).astype(int)
    features_df['is_friday'] = (df['Date'].dt.dayofweek == 4).astype(int)
    
    # Month effect
    features_df['month'] = df['Date'].dt.month
    
    # Simple trend
    features_df['trend_7'] = df[target_col].rolling(7).apply(
        lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x)==7 else np.nan
    ).shift(1)
    
    # Remove rows with NaN
    features_df = features_df.dropna()
    
    return features_df

# ==================== SUPER OPTIMIZED TRAINING ====================
def train_super_models(df):
    """ٹریننگ جو واقعی کام کرے گی"""
    print("\n" + "="*80)
    print("🤖 SUPER OPTIMIZED TRAINING")
    print("="*80)
    
    all_models = {}
    
    for city in ['Rawalpindi', 'Lahore']:
        print(f"\n📍 {city.upper()}")
        print("-" * 60)
        
        city_models = {}
        
        for price_type in ['Open', 'Close', 'FarmRate', 'DOC']:
            print(f"\n🎯 {price_type}...")
            
            # Create features
            features_df = create_smart_features(df, city, price_type)
            if features_df is None or len(features_df) < 100:
                print("   ⚠️  Not enough data")
                continue
            
            # Separate features and target
            X = features_df.drop('target', axis=1).values
            y = features_df['target'].values
            
            # Time-based split (80/20)
            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            print(f"   Train: {len(X_train)}, Test: {len(X_test)}")
            
            # ONLY USE XGBoost - بہترین ہے
            model = XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0
            )
            
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_pred = np.maximum(y_pred, 0)  # No negative prices
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Accuracy within 3 Rs
            within_3 = np.sum(np.abs(y_test - y_pred) <= 3) / len(y_test) * 100
            within_5 = np.sum(np.abs(y_test - y_pred) <= 5) / len(y_test) * 100
            within_10 = np.sum(np.abs(y_test - y_pred) <= 10) / len(y_test) * 100
            
            print(f"   MAE: {mae:.2f} Rs | R²: {r2:.4f}")
            print(f"   Accuracy (±3Rs): {within_3:.1f}% | (±5Rs): {within_5:.1f}% | (±10Rs): {within_10:.1f}%")
            
            # Check if target achieved
            if mae <= 3:
                print("   🎉 TARGET ACHIEVED! MAE ≤ 3 Rs")
            elif mae <= 5:
                print("   ✅ EXCELLENT! MAE ≤ 5 Rs")
            elif mae <= 10:
                print("   👍 GOOD! MAE ≤ 10 Rs")
            else:
                print("   ⚠️  Needs improvement")
            
            # Show sample predictions
            print(f"\n   📊 SAMPLE PREDICTIONS (last 5 days):")
            print(f"   {'Actual':>10} {'Predicted':>10} {'Error':>10}")
            for i in range(min(5, len(y_test))):
                idx = -i-1
                actual = y_test[idx]
                pred = y_pred[idx]
                error = actual - pred
                print(f"   {actual:10.2f} {pred:10.2f} {error:10.2f}")
            
            # Save model
            city_models[price_type.lower()] = {
                'model': model,
                'features': features_df.drop('target', axis=1).columns.tolist(),
                'mae': mae,
                'r2': r2,
                'within_3': within_3,
                'within_5': within_5,
                'last_date': df['Date'].max()
            }
        
        all_models[city] = city_models
    
    # Save all models
    if all_models:
        model_file = os.path.join(MODELS_DIR, 'super_models.joblib')
        joblib.dump(all_models, model_file)
        print(f"\n💾 Models saved: {model_file}")
        
        # Summary
        print("\n" + "="*80)
        print("📊 FINAL SUMMARY")
        print("="*80)
        
        for city, models in all_models.items():
            print(f"\n{city.upper()}:")
            for pt, info in models.items():
                status = "🎉" if info['mae'] <= 3 else "✅" if info['mae'] <= 5 else "👍" if info['mae'] <= 10 else "⚠️ "
                print(f"   {status} {pt.upper():8s} | MAE={info['mae']:5.2f} | ±3Rs:{info['within_3']:5.1f}% | ±5Rs:{info['within_5']:5.1f}%")
    
    return all_models

# ==================== SIMPLE PREDICTOR ====================
def predict_price(models, df, city, date_str):
    """سادہ اور درست پیشنگوئی"""
    
    try:
        target_date = pd.to_datetime(date_str)
    except:
        return "❌ Invalid date format. Use YYYY-MM-DD"
    
    if city not in models:
        return "❌ City not found"
    
    # Check historical data
    historical = df[df['Date'] == target_date]
    if not historical.empty:
        row = historical.iloc[0]
        result = f"\n📅 HISTORICAL DATA - {city} ({date_str})\n"
        result += "="*50 + "\n"
        for pt in ['Open', 'Close', 'FarmRate', 'DOC']:
            col = f'{city}_{pt}'
            if col in row:
                result += f"   {pt:8s}: Rs {row[col]:.2f}\n"
        return result
    
    # Future prediction
    latest_date = df['Date'].max()
    days_ahead = (target_date - latest_date).days
    
    if days_ahead < 0:
        return "❌ Date is in the past"
    
    result = f"\n🔮 FUTURE PREDICTION - {city} ({date_str})\n"
    result += f"📅 {days_ahead} days ahead of {latest_date.date()}\n"
    result += "="*50 + "\n"
    
    for price_type in ['Open', 'Close', 'FarmRate', 'DOC']:
        if price_type.lower() not in models[city]:
            continue
        
        model_info = models[city][price_type.lower()]
        model = model_info['model']
        features_list = model_info['features']
        
        # Get latest values for features
        latest = df.iloc[-1]
        target_col = f'{city}_{price_type}'
        
        # Create feature vector
        feature_values = []
        for feat in features_list:
            if feat.startswith('lag_'):
                lag = int(feat.split('_')[1])
                if len(df) >= lag:
                    feature_values.append(df[target_col].iloc[-lag])
                else:
                    feature_values.append(df[target_col].iloc[-1])
            elif feat.startswith('ma_'):
                window = int(feat.split('_')[1])
                if len(df) >= window:
                    feature_values.append(df[target_col].iloc[-window:].mean())
                else:
                    feature_values.append(df[target_col].iloc[-1])
            elif feat == 'day_of_week':
                feature_values.append(target_date.dayofweek)
            elif feat == 'is_monday':
                feature_values.append(1 if target_date.dayofweek == 0 else 0)
            elif feat == 'is_friday':
                feature_values.append(1 if target_date.dayofweek == 4 else 0)
            elif feat == 'month':
                feature_values.append(target_date.month)
            elif feat == 'trend_7':
                if len(df) >= 7:
                    vals = df[target_col].iloc[-7:].values
                    feature_values.append(np.polyfit(range(7), vals, 1)[0])
                else:
                    feature_values.append(0)
            else:
                feature_values.append(0)
        
        # Predict
        X = np.array([feature_values])
        prediction = model.predict(X)[0]
        prediction = max(prediction, 0)
        
        # Get latest actual price
        latest_price = df[target_col].iloc[-1] if target_col in df.columns else 0
        
        result += f"   {price_type:8s}: Rs {prediction:.2f} (Latest: Rs {latest_price:.2f})\n"
        result += f"          Error margin: ±{model_info['mae']:.2f} Rs\n"
    
    return result

# ==================== MAIN FUNCTION ====================
def main():
    print("\n🚀 STARTING SUPER PREDICTOR...")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Check model file
    model_file = os.path.join(MODELS_DIR, 'super_models.joblib')
    
    if os.path.exists(model_file):
        print(f"\n📂 Found existing models")
        choice = input("Load existing models? (y/n): ").strip().lower()
        
        if choice == 'y':
            try:
                models = joblib.load(model_file)
                print("✅ Models loaded")
            except:
                print("❌ Failed to load. Training new...")
                models = train_super_models(df)
        else:
            models = train_super_models(df)
    else:
        print("\n🔄 No existing models. Training...")
        models = train_super_models(df)
    
    if not models:
        print("❌ No models available")
        return
    
    # Interactive prediction
    print("\n" + "="*80)
    print("💡 PREDICTION MODE")
    print("="*80)
    print("Type 'exit' to quit\n")
    
    while True:
        city = input("🏙️  City (Rawalpindi/Lahore): ").strip()
        if city.lower() == 'exit':
            break
        
        if city not in ['Rawalpindi', 'Lahore']:
            print("❌ Invalid city")
            continue
        
        date = input("📅 Date (YYYY-MM-DD): ").strip()
        if date.lower() == 'exit':
            break
        
        result = predict_price(models, df, city, date)
        print(result)
        
        if input("\n📅 Another prediction? (y/n): ").lower() != 'y':
            break
    
    print("\n✅ Thank you for using Poultry Price Predictor!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")

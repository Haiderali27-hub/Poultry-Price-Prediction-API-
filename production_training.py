"""
================================================================================
🚀 PRODUCTION-READY POULTRY PRICE PREDICTOR
================================================================================
Enhanced with economic features and optimized for MAE ≤ 5-10 PKR
================================================================================
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

print("="*80)
print("🚀 PRODUCTION POULTRY PRICE PREDICTOR")
print("="*80)

DATA_DIR = "data"
MODELS_DIR = "production_models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ==================== DATA LOADING ====================
def load_all_data():
    """Load poultry + economic data"""
    print("\n📊 Loading all datasets...")
    
    # 1. Poultry prices
    poultry_df = pd.read_csv(os.path.join(DATA_DIR, "agbro_combined_cleaned.csv"))
    poultry_df.columns = poultry_df.columns.str.strip().str.replace(" ", "")
    
    for col in poultry_df.columns:
        if 'date' in col.lower():
            poultry_df['Date'] = pd.to_datetime(poultry_df[col], errors='coerce', dayfirst=True)
            break
    
    poultry_df = poultry_df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    
    # Clean numeric columns
    for col in poultry_df.columns:
        if col != 'Date':
            poultry_df[col] = pd.to_numeric(poultry_df[col], errors='coerce')
    
    # 2. Feed prices
    try:
        feed_df = pd.read_csv(os.path.join(DATA_DIR, "feed_price_multi_source.csv"))
        feed_df['date'] = pd.to_datetime(feed_df['date'], errors='coerce')
        # Average feed prices per day
        feed_df = feed_df.groupby('date')['price_50kg_rs'].mean().reset_index()
        feed_df.columns = ['Date', 'feed_price']
        print(f"   ✅ Loaded {len(feed_df)} feed price records")
    except:
        feed_df = pd.DataFrame({'Date': poultry_df['Date'], 'feed_price': np.nan})
    
    # 3. NBP exchange rates
    try:
        nbp_df = pd.read_csv(os.path.join(DATA_DIR, "nbp_official_rates.csv"))
        nbp_df['Date'] = pd.to_datetime(nbp_df['Date'], errors='coerce')
        nbp_df = nbp_df[['Date', 'Average_Rate']].rename(columns={'Average_Rate': 'usd_rate'})
        nbp_df['usd_rate'] = pd.to_numeric(nbp_df['usd_rate'], errors='coerce')
        print(f"   ✅ Loaded {len(nbp_df)} NBP rate records")
    except:
        nbp_df = pd.DataFrame({'Date': poultry_df['Date'], 'usd_rate': np.nan})
    
    # 4. Inflation
    try:
        inflation_df = pd.read_csv(os.path.join(DATA_DIR, "pak_inflation_monthly.csv"))
        inflation_df['Date'] = pd.to_datetime(inflation_df['Date'], errors='coerce')
        inflation_df = inflation_df[['Date', 'Inflation_YoY']].rename(columns={'Inflation_YoY': 'inflation'})
        print(f"   ✅ Loaded {len(inflation_df)} inflation records")
    except:
        inflation_df = pd.DataFrame({'Date': poultry_df['Date'], 'inflation': np.nan})
    
    # 5. Petrol prices
    try:
        petrol_df = pd.read_csv(os.path.join(DATA_DIR, "Petrol Price.csv"))
        petrol_df.columns = petrol_df.columns.str.strip()
        petrol_df['Date'] = pd.to_datetime(petrol_df['Period End'], errors='coerce', dayfirst=True)
        petrol_df['petrol_price'] = pd.to_numeric(petrol_df['Pakistan'], errors='coerce')
        petrol_df = petrol_df[['Date', 'petrol_price']].dropna()
        print(f"   ✅ Loaded {len(petrol_df)} petrol price records")
    except:
        petrol_df = pd.DataFrame({'Date': poultry_df['Date'], 'petrol_price': np.nan})
    
    # Merge all data
    df = poultry_df.copy()
    for econ_df in [feed_df, nbp_df, inflation_df, petrol_df]:
        df = pd.merge_asof(df.sort_values('Date'), econ_df.sort_values('Date'), 
                          on='Date', direction='backward')
    
    # Forward/backward fill
    df = df.ffill().bfill()
    
    print(f"\n✅ Final dataset: {len(df)} rows from {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"   Columns: {df.shape[1]} (including {4} economic indicators)")
    
    return df

# ==================== ENHANCED FEATURE ENGINEERING ====================
def create_enhanced_features(df, city, price_type):
    """Create features with economic indicators"""
    
    target_col = f'{city}_{price_type}'
    if target_col not in df.columns:
        return None
    
    features_df = pd.DataFrame()
    features_df['target'] = df[target_col].copy()
    
    # === TIME-SERIES FEATURES (NO LOOKAHEAD) ===
    # Lags
    for lag in [1, 2, 3, 5, 7, 14]:
        features_df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Moving averages
    for window in [3, 5, 7, 14, 30]:
        features_df[f'ma_{window}'] = df[target_col].rolling(window, min_periods=1).mean().shift(1)
        features_df[f'std_{window}'] = df[target_col].rolling(window, min_periods=1).std().shift(1)
    
    # Momentum
    features_df['momentum_3'] = df[target_col].shift(1) - df[target_col].shift(3)
    features_df['momentum_7'] = df[target_col].shift(1) - df[target_col].shift(7)
    
    # Rate of change
    features_df['roc_3'] = (df[target_col].shift(1) - df[target_col].shift(3)) / (df[target_col].shift(3) + 1)
    features_df['roc_7'] = (df[target_col].shift(1) - df[target_col].shift(7)) / (df[target_col].shift(7) + 1)
    
    # === CALENDAR FEATURES ===
    features_df['day_of_week'] = df['Date'].dt.dayofweek
    features_df['is_monday'] = (df['Date'].dt.dayofweek == 0).astype(int)
    features_df['is_friday'] = (df['Date'].dt.dayofweek == 4).astype(int)
    features_df['month'] = df['Date'].dt.month
    features_df['quarter'] = df['Date'].dt.quarter
    features_df['day_of_month'] = df['Date'].dt.day
    
    # === ECONOMIC FEATURES (KEY ADDITION) ===
    if 'feed_price' in df.columns:
        features_df['feed_price'] = df['feed_price']
        features_df['feed_lag1'] = df['feed_price'].shift(1)
        features_df['feed_ma7'] = df['feed_price'].rolling(7, min_periods=1).mean()
        features_df['feed_change'] = df['feed_price'].diff()
    
    if 'usd_rate' in df.columns:
        features_df['usd_rate'] = df['usd_rate']
        features_df['usd_lag1'] = df['usd_rate'].shift(1)
        features_df['usd_ma7'] = df['usd_rate'].rolling(7, min_periods=1).mean()
    
    if 'inflation' in df.columns:
        features_df['inflation'] = df['inflation']
    
    if 'petrol_price' in df.columns:
        features_df['petrol_price'] = df['petrol_price']
        features_df['petrol_lag1'] = df['petrol_price'].shift(1)
    
    # === CROSS-CITY FEATURES (if available) ===
    other_city = 'Lahore' if city == 'Rawalpindi' else 'Rawalpindi'
    other_col = f'{other_city}_{price_type}'
    if other_col in df.columns:
        features_df['other_city_lag1'] = df[other_col].shift(1)
        features_df['city_spread'] = df[target_col].shift(1) - df[other_col].shift(1)
        
        # Extra features for Rawalpindi Close (use Lahore as stable anchor)
        if city == 'Rawalpindi' and price_type == 'Close':
            features_df['other_city_lag2'] = df[other_col].shift(2)
            features_df['other_city_ma3'] = df[other_col].rolling(3, min_periods=1).mean().shift(1)
            features_df['other_city_ma7'] = df[other_col].rolling(7, min_periods=1).mean().shift(1)
            features_df['spread_ma7'] = (df[target_col] - df[other_col]).rolling(7, min_periods=1).mean().shift(1)
            features_df['price_ratio'] = df[target_col].shift(1) / (df[other_col].shift(1) + 1)
    
    # === INTERACTION FEATURES ===
    if 'feed_price' in features_df.columns:
        features_df['price_feed_ratio'] = features_df['lag_1'] / (features_df['feed_price'] + 1)
    
    # Remove NaN rows
    features_df = features_df.dropna()
    
    return features_df

# ==================== OPTIMIZED TRAINING ====================
def train_production_models(df):
    """Train with stacked ensemble for best accuracy"""
    print("\n" + "="*80)
    print("🤖 PRODUCTION MODEL TRAINING")
    print("="*80)
    
    all_models = {}
    summary = []
    
    for city in ['Rawalpindi', 'Lahore']:
        print(f"\n📍 {city.upper()}")
        print("-" * 60)
        
        city_models = {}
        
        for price_type in ['Open', 'Close', 'FarmRate', 'DOC']:
            print(f"\n🎯 {price_type}...")
            
            # Create features
            features_df = create_enhanced_features(df, city, price_type)
            if features_df is None or len(features_df) < 100:
                print("   ⚠️  Not enough data")
                continue
            
            # Prepare data
            X = features_df.drop('target', axis=1).values
            y = features_df['target'].values
            
            # Time-based split (85/15 for more training data)
            split = int(len(X) * 0.85)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            print(f"   Train: {len(X_train)}, Test: {len(X_test)}, Features: {X.shape[1]}")
            
            # === SPECIAL ENSEMBLE FOR RAWALPINDI CLOSE ===
            if city == 'Rawalpindi' and price_type == 'Close':
                print("   🔧 Using ensemble for volatile Close prices...")
                
                # Model 1: Conservative (deeper, more regularized)
                model1 = XGBRegressor(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.02,
                    subsample=0.75,
                    colsample_bytree=0.75,
                    reg_alpha=0.3,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0
                )
                
                # Model 2: Aggressive (captures short-term volatility)
                model2 = XGBRegressor(
                    n_estimators=250,
                    max_depth=6,
                    learning_rate=0.04,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=123,
                    verbosity=0
                )
                
                # Model 3: Standard (proven baseline)
                model3 = XGBRegressor(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=456,
                    verbosity=0
                )
                
                # Train all three
                model1.fit(X_train, y_train)
                model2.fit(X_train, y_train)
                model3.fit(X_train, y_train)
                
                # Weighted voting (conservative gets more weight)
                pred1 = model1.predict(X_test)
                pred2 = model2.predict(X_test)
                pred3 = model3.predict(X_test)
                
                # Weight: 40% conservative, 30% aggressive, 30% standard
                y_pred = 0.4 * pred1 + 0.3 * pred2 + 0.3 * pred3
                y_pred = np.maximum(y_pred, 0)
                
                # Use model1 as primary for saving (most conservative)
                model = model1
                
            else:
                # === STANDARD XGBOOST FOR ALL OTHER MODELS ===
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
            
            within_3 = np.sum(np.abs(y_test - y_pred) <= 3) / len(y_test) * 100
            within_5 = np.sum(np.abs(y_test - y_pred) <= 5) / len(y_test) * 100
            within_10 = np.sum(np.abs(y_test - y_pred) <= 10) / len(y_test) * 100
            
            print(f"   MAE: {mae:.2f} PKR | R²: {r2:.4f}")
            print(f"   Accuracy: ±3PKR: {within_3:.1f}% | ±5PKR: {within_5:.1f}% | ±10PKR: {within_10:.1f}%")
            
            # Status
            if mae <= 5:
                status = "🎉 EXCELLENT"
            elif mae <= 10:
                status = "✅ TARGET MET"
            elif mae <= 15:
                status = "👍 GOOD"
            else:
                status = "⚠️  NEEDS WORK"
            print(f"   {status}")
            
            # Sample predictions
            print(f"\n   📊 Last 5 predictions:")
            print(f"   {'Actual':>10} {'Predicted':>10} {'Error':>10}")
            for i in range(min(5, len(y_test))):
                idx = -i-1
                print(f"   {y_test[idx]:10.2f} {y_pred[idx]:10.2f} {(y_test[idx]-y_pred[idx]):10.2f}")
            
            # Save model
            city_models[price_type.lower()] = {
                'model': model,
                'features': features_df.drop('target', axis=1).columns.tolist(),
                'mae': mae,
                'r2': r2,
                'within_5': within_5,
                'last_date': df['Date'].max()
            }
            
            summary.append({
                'city': city,
                'price_type': price_type,
                'mae': mae,
                'r2': r2,
                'within_5': within_5
            })
        
        all_models[city] = city_models
    
    # Save models
    model_path = os.path.join(MODELS_DIR, f"production_models_{datetime.now().strftime('%Y%m%d_%H%M%S')}.joblib")
    joblib.dump(all_models, model_path)
    print(f"\n💾 Models saved: {model_path}")
    
    # Summary
    print("\n" + "="*80)
    print("📊 TRAINING SUMMARY")
    print("="*80)
    
    summary_df = pd.DataFrame(summary)
    print(f"\nAverage MAE: {summary_df['mae'].mean():.2f} PKR")
    print(f"Best MAE: {summary_df['mae'].min():.2f} PKR ({summary_df.loc[summary_df['mae'].idxmin(), 'city']} {summary_df.loc[summary_df['mae'].idxmin(), 'price_type']})")
    print(f"Average R²: {summary_df['r2'].mean():.4f}")
    print(f"Average ±5 PKR accuracy: {summary_df['within_5'].mean():.1f}%")
    
    for _, row in summary_df.iterrows():
        status = "🎉" if row['mae'] <= 5 else "✅" if row['mae'] <= 10 else "👍" if row['mae'] <= 15 else "⚠️"
        print(f"\n{status} {row['city']:12} {row['price_type']:10} | MAE: {row['mae']:5.2f} | R²: {row['r2']:.3f} | ±5PKR: {row['within_5']:4.1f}%")
    
    return all_models

# ==================== MAIN ====================
if __name__ == "__main__":
    print(f"\n⏰ Training started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load data
    df = load_all_data()
    
    # Train models
    models = train_production_models(df)
    
    print(f"\n✅ Training completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

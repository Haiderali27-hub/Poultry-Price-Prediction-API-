"""
================================================================================
COMMERCIAL POULTRY PRICE PREDICTOR V2.0 (DATA-FIXED)
================================================================================
Fixed data issues and optimized for business use
================================================================================
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

print("="*80)
print("🏢 POULTRY PRICE PREDICTOR V2.0 (DATA FIXED)")
print("="*80)
print("\n💼 Business-ready with corrected data | Target MAE ≤ 5.0")
print("="*80)

# ==================== CONFIGURATION ====================
DATA_DIR = "data"
MODEL_DIR = "models_fixed"
os.makedirs(MODEL_DIR, exist_ok=True)

ECONOMIC_DATASETS = {
    'feed': {
        'file': 'feed_price_multi_source.csv',
        'date_col': 'date',
        'value_col': 'price_50kg_rs'
    },
    'nbp': {
        'file': 'nbp_official_rates.csv',
        'date_col': 'Date',
        'value_col': 'Average_Rate'
    },
    'inflation': {
        'file': 'pak_inflation_monthly.csv',
        'date_col': 'Date',
        'value_col': 'Inflation_YoY'
    },
    'petrol': {
        'file': 'Petrol Price.csv',
        'date_col': 'Period End',
        'value_col': 'Pakistan'
    }
}

POULTRY_FILE = "agbro_combined_cleaned.csv"
CITIES = ['Rawalpindi', 'Lahore']
PRICE_TYPES = ['Open', 'Close', 'FarmRate', 'DOC']

# ==================== FIXED DATA LOADING ====================
def load_and_fix_data():
    """Load and fix all data issues"""
    print("\n" + "="*80)
    print("🛠️  LOADING & FIXING DATA")
    print("="*80)
    
    # 1. FIX POULTRY DATA
    print("\n🐔 Fixing poultry data...")
    poultry_path = os.path.join(DATA_DIR, POULTRY_FILE)
    
    try:
        # Load with flexible date parsing
        poultry_df = pd.read_csv(poultry_path)
        
        # FIX 1: Remove spaces from column names
        poultry_df.columns = poultry_df.columns.str.strip().str.replace(' ', '_')
        
        print(f"   Original columns: {list(poultry_df.columns)}")
        
        # FIX 2: Standardize column names
        rename_map = {}
        for col in poultry_df.columns:
            if 'Farm_Rate' in col:
                rename_map[col] = col.replace('Farm_Rate', 'FarmRate')
            if 'Per_30_Dozens' in col:
                rename_map[col] = col.replace('Per_30_Dozens', 'Per30Dozens')
        
        if rename_map:
            poultry_df = poultry_df.rename(columns=rename_map)
            print(f"   Renamed columns: {rename_map}")
        
        # FIX 3: Fix Date column
        poultry_df['Date'] = pd.to_datetime(poultry_df['Date'], dayfirst=True, errors='coerce')
        
        # Remove invalid dates
        initial_len = len(poultry_df)
        poultry_df = poultry_df.dropna(subset=['Date'])
        removed = initial_len - len(poultry_df)
        if removed > 0:
            print(f"   Removed {removed} rows with invalid dates")
        
        # FIX 4: Remove duplicate dates
        duplicates = poultry_df['Date'].duplicated().sum()
        if duplicates > 0:
            print(f"   Found {duplicates} duplicate dates - removing")
            poultry_df = poultry_df.drop_duplicates(subset=['Date'], keep='first')
        
        # Sort by date
        poultry_df = poultry_df.sort_values('Date').reset_index(drop=True)
        
        # Forward fill missing values
        poultry_df.ffill(inplace=True)
        poultry_df.bfill(inplace=True)
        
        print(f"   ✅ Fixed: {len(poultry_df)} records")
        print(f"   📅 Date range: {poultry_df['Date'].min().date()} to {poultry_df['Date'].max().date()}")
        
        # Verify we have the right columns
        expected_cols = []
        for city in CITIES:
            for price_type in PRICE_TYPES:
                expected_cols.append(f"{city}_{price_type}")
        
        missing_cols = [col for col in expected_cols if col not in poultry_df.columns]
        if missing_cols:
            print(f"   ⚠️  Missing columns: {missing_cols}")
        
        # Show sample
        print(f"\n   📋 Sample data:")
        print(poultry_df[['Date', 'Rawalpindi_Open', 'Rawalpindi_Close', 'Rawalpindi_FarmRate']].head(3))
        
    except Exception as e:
        print(f"   ❌ Error fixing poultry data: {str(e)}")
        return None, None
    
    # 2. FIX ECONOMIC DATA
    print("\n📈 Fixing economic data...")
    economic_data = {}
    
    for name, config in ECONOMIC_DATASETS.items():
        file_path = os.path.join(DATA_DIR, config['file'])
        
        if not os.path.exists(file_path):
            print(f"   ⚠️  {name}: File not found")
            continue
        
        try:
            print(f"   Loading {name}...")
            
            if name == 'feed':
                # Feed has US date format (MM/DD/YYYY)
                df = pd.read_csv(file_path)
                df[config['date_col']] = pd.to_datetime(df[config['date_col']], format='%m/%d/%Y', errors='coerce')
                df = df.dropna(subset=[config['date_col'], config['value_col']])
                df = df.sort_values(config['date_col']).reset_index(drop=True)
                
                # Check if dates are in correct order
                if len(df) > 1 and df[config['date_col']].iloc[0] > df[config['date_col']].iloc[-1]:
                    print(f"     ⚠️  Dates reversed - fixing")
                    df = df.sort_values(config['date_col']).reset_index(drop=True)
                
            elif name == 'petrol':
                df = pd.read_csv(file_path, skiprows=[1])
                df = df[['Period End', 'Pakistan']].copy()
                df['Pakistan'] = pd.to_numeric(df['Pakistan'].astype(str).str.replace('PKR', '').str.replace('Rs', '').str.strip(), errors='coerce')
                df['Period End'] = pd.to_datetime(df['Period End'], format='%d-%b-%y', errors='coerce')
                df = df.rename(columns={'Period End': 'Date', 'Pakistan': config['value_col']})
            
            elif name == 'nbp':
                df = pd.read_csv(file_path)
                df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y', errors='coerce')
                df[config['value_col']] = pd.to_numeric(df[config['value_col']], errors='coerce')
                df = df[['Date', config['value_col']]].copy()
            
            elif name == 'inflation':
                df = pd.read_csv(file_path)
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                df[config['value_col']] = pd.to_numeric(df[config['value_col']], errors='coerce')
                df = df[['Date', config['value_col']]].copy()
            
            # Clean up
            df = df.dropna(subset=['Date', config['value_col']])
            df = df.sort_values('Date').reset_index(drop=True)
            
            # Rename column
            col_name = f"{name}_{config['value_col']}"
            df = df.rename(columns={config['value_col']: col_name})
            
            economic_data[name] = df
            
            print(f"     ✅ {len(df)} records | Range: {df['Date'].min().date()} to {df['Date'].max().date()}")
            
        except Exception as e:
            print(f"     ❌ Error: {str(e)[:80]}")
            continue
    
    return poultry_df, economic_data

# ==================== CREATE DATASET ====================
def create_fixed_dataset(poultry_df, economic_data):
    """Create fixed dataset with proper merging"""
    print("\n" + "="*80)
    print("🔗 CREATING FIXED DATASET")
    print("="*80)
    
    if poultry_df is None:
        print("❌ No poultry data")
        return None
    
    # Start with poultry data
    data = poultry_df.copy()
    
    print(f"   Base poultry data: {len(data)} records")
    
    # Merge economic data
    if economic_data:
        print(f"   Merging {len(economic_data)} economic datasets...")
        
        for name, econ_df in economic_data.items():
            if econ_df is not None and len(econ_df) > 0:
                # Ensure Date is datetime
                econ_df['Date'] = pd.to_datetime(econ_df['Date'])
                data['Date'] = pd.to_datetime(data['Date'])
                
                # Merge using forward fill approach
                # First, create full date range
                min_date = min(data['Date'].min(), econ_df['Date'].min())
                max_date = max(data['Date'].max(), econ_df['Date'].max())
                
                date_range = pd.date_range(start=min_date, end=max_date, freq='D')
                date_df = pd.DataFrame({'Date': date_range})
                
                # Merge economic data to date range
                date_df = date_df.merge(econ_df, on='Date', how='left')
                
                # Forward fill economic data
                econ_col = [c for c in date_df.columns if c != 'Date'][0]
                date_df[econ_col] = date_df[econ_col].ffill().bfill()
                
                # Merge back to main data
                data = data.merge(date_df, on='Date', how='left')
                
                print(f"     ✅ Added {name}: {econ_col}")
    
    # Fill any remaining NaN
    data = data.fillna(method='ffill').fillna(method='bfill')
    
    print(f"\n   ✅ Final dataset: {len(data)} records")
    print(f"   📊 Total columns: {len(data.columns)}")
    
    # Show column types
    print(f"\n   📋 Column summary:")
    price_cols = [c for c in data.columns if any(city in c for city in CITIES)]
    econ_cols = [c for c in data.columns if any(eco in c for eco in ['feed', 'nbp', 'inflation', 'petrol'])]
    
    print(f"     Price columns: {len(price_cols)}")
    print(f"     Economic columns: {len(econ_cols)}")
    
    return data

# ==================== CREATE FEATURES ====================
def create_basic_features(data, city, price_type):
    """Create basic but effective features"""
    price_col = f'{city}_{price_type}'
    
    if price_col not in data.columns:
        print(f"   ⚠️  {price_col} not found")
        return None
    
    df = data.copy()
    
    # 1. Lag features (most important)
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f'{price_col}_lag{lag}'] = df[price_col].shift(lag)
    
    # 2. Moving averages
    for window in [3, 7, 14, 30]:
        df[f'{price_col}_ma{window}'] = df[price_col].rolling(window).mean()
    
    # 3. Time features
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    df['year'] = df['Date'].dt.year
    
    # 4. Economic features if available
    if 'feed_price_50kg_rs' in df.columns:
        df['feed_lag1'] = df['feed_price_50kg_rs'].shift(1)
        df['price_feed_ratio'] = df[price_col] / (df['feed_price_50kg_rs'] + 1)
    
    if 'petrol_Pakistan' in df.columns:
        df['petrol_lag1'] = df['petrol_Pakistan'].shift(1)
    
    if 'nbp_Average_Rate' in df.columns:
        df['nbp_lag1'] = df['nbp_Average_Rate'].shift(1)
    
    # 5. Cross-city features
    for other_city in [c for c in CITIES if c != city]:
        other_col = f'{other_city}_{price_type}'
        if other_col in df.columns:
            df[f'{other_city}_lag1'] = df[other_col].shift(1)
    
    # Fill NaN
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    # Remove initial rows with NaN from lagging
    df = df.iloc[30:].reset_index(drop=True)
    
    print(f"   Created {len(df.columns)} features for {price_col}")
    
    return df

# ==================== TRAIN MODEL ====================
def train_model(data, city, price_type):
    """Train a single model"""
    price_col = f'{city}_{price_type}'
    
    if data is None or len(data) < 100:
        print(f"   ⚠️  Not enough data")
        return None
    
    # Prepare features
    exclude_cols = ['Date', price_col]
    feature_cols = [col for col in data.columns if col not in exclude_cols and data[col].dtype in ['int64', 'float64']]
    
    X = data[feature_cols].values
    y = data[price_col].values
    
    # Split (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\n   🎯 Training {price_col}")
    print(f"   📊 Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"   🔍 Features: {len(feature_cols)}")
    
    # Train Random Forest (usually best for this)
    try:
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Calculate accuracy percentage
        avg_price = y_test.mean()
        accuracy = max(0, 100 - (mae / avg_price * 100))
        
        print(f"   ✅ MAE: {mae:.3f} | R²: {r2:.4f} | Accuracy: {accuracy:.1f}%")
        
        if mae <= 5.0:
            print("   🎯 EXCELLENT: MAE ≤ 5.0")
        elif mae <= 10.0:
            print("   👍 GOOD: MAE ≤ 10.0")
        
        return {
            'model': model,
            'mae': mae,
            'r2': r2,
            'accuracy': accuracy,
            'features': feature_cols,
            'test_size': len(X_test)
        }
        
    except Exception as e:
        print(f"   ❌ Training failed: {str(e)[:50]}")
        return None

# ==================== MAIN TRAINING ====================
def train_all_fixed():
    """Train all models with fixed data"""
    print("\n" + "="*80)
    print("🏭 TRAINING WITH FIXED DATA")
    print("="*80)
    
    # Load and fix data
    poultry_df, economic_data = load_and_fix_data()
    
    if poultry_df is None:
        print("❌ Failed to load poultry data")
        return None, None
    
    # Create dataset
    full_data = create_fixed_dataset(poultry_df, economic_data)
    
    if full_data is None:
        print("❌ Failed to create dataset")
        return None, None
    
    # Train models
    print("\n" + "="*80)
    print("🤖 TRAINING MODELS")
    print("="*80)
    
    all_models = {}
    
    for city in CITIES:
        print(f"\n📍 {city.upper()}")
        print("-" * 60)
        
        city_models = {}
        
        for price_type in PRICE_TYPES:
            print(f"\n🎯 {price_type}:")
            print("-" * 40)
            
            # Create features
            features_data = create_basic_features(full_data, city, price_type)
            
            if features_data is None:
                continue
            
            # Train model
            model_info = train_model(features_data, city, price_type)
            
            if model_info:
                city_models[price_type.lower()] = model_info
                city_models[f'{price_type.lower()}_data'] = features_data
        
        if city_models:
            all_models[city] = city_models
    
    # Save models
    if all_models:
        model_file = os.path.join(MODEL_DIR, 'fixed_models.joblib')
        
        save_data = {
            'models': all_models,
            'metadata': {
                'train_date': datetime.now().strftime('%Y-%m-%d'),
                'version': '2.0_fixed',
                'cities': CITIES,
                'price_types': PRICE_TYPES
            }
        }
        
        joblib.dump(save_data, model_file, compress=3)
        print(f"\n💾 Saved models to: {model_file}")
        
        # Summary
        print("\n" + "="*80)
        print("📈 FINAL RESULTS")
        print("="*80)
        
        for city in all_models:
            print(f"\n{city.upper()}:")
            for price_type in PRICE_TYPES:
                pt = price_type.lower()
                if pt in all_models[city]:
                    mae = all_models[city][pt]['mae']
                    if mae <= 5.0:
                        status = "🎯 EXCELLENT"
                    elif mae <= 10.0:
                        status = "👍 GOOD"
                    elif mae <= 20.0:
                        status = "⚠️  FAIR"
                    else:
                        status = "❌ POOR"
                    print(f"   {price_type}: MAE={mae:.3f} {status}")
    
    return all_models, full_data

# ==================== PREDICTION ====================
def predict_fixed(city, target_date, all_models, full_data):
    """Make prediction"""
    
    if city not in all_models:
        return None
    
    # Convert target date
    if isinstance(target_date, str):
        target_date = pd.to_datetime(target_date)
    
    result = {
        'city': city,
        'date': target_date,
        'type': 'future'
    }
    
    # Check if historical
    historical = full_data[full_data['Date'] == target_date]
    if not historical.empty:
        result['type'] = 'historical'
        row = historical.iloc[0]
        for price_type in PRICE_TYPES:
            col = f'{city}_{price_type}'
            if col in row:
                result[price_type.lower()] = float(row[col])
        return result
    
    # Future prediction
    latest_date = full_data['Date'].max()
    days_ahead = (target_date - latest_date).days
    
    result['latest_date'] = latest_date
    result['days_ahead'] = days_ahead
    
    if days_ahead > 30:
        result['warning'] = f"Prediction {days_ahead} days ahead - reduced confidence"
    
    # Get latest row for economic context
    latest_row = full_data[full_data['Date'] == latest_date]
    if len(latest_row) > 0:
        latest_row = latest_row.iloc[0]
        econ_context = {}
        for col in ['feed_price_50kg_rs', 'nbp_Average_Rate', 'petrol_Pakistan', 'inflation_Inflation_YoY']:
            if col in latest_row:
                econ_context[col] = float(latest_row[col])
        result['economic_context'] = econ_context
    
    # Make predictions
    for price_type in PRICE_TYPES:
        pt = price_type.lower()
        
        if pt not in all_models[city]:
            continue
        
        model_info = all_models[city][pt]
        features_data = all_models[city][f'{pt}_data']
        
        # Get latest feature values
        latest_features = features_data.iloc[[-1]].copy()
        
        # Create prediction input
        feature_vector = {}
        for feat in model_info['features']:
            if feat in latest_features.columns:
                feature_vector[feat] = latest_features[feat].values[0]
            else:
                feature_vector[feat] = 0
        
        X_pred = pd.DataFrame([feature_vector])[model_info['features']].values
        
        # Predict
        prediction = model_info['model'].predict(X_pred)[0]
        
        # Adjust for future (simple trend)
        if days_ahead > 0:
            # Add 0.1% per day (approximate daily increase)
            prediction = prediction * (1 + (0.001 * days_ahead))
        
        # Ensure realistic
        if price_type == 'DOC':
            prediction = max(prediction, 20)
        else:
            prediction = max(prediction, 100)
        
        result[pt] = {
            'prediction': float(prediction),
            'mae': float(model_info['mae']),
            'accuracy': float(model_info['accuracy'])
        }
    
    return result

# ==================== MAIN ====================
def main():
    """Main function"""
    
    print("\n🚀 Starting Fixed Predictor...")
    
    model_file = os.path.join(MODEL_DIR, 'fixed_models.joblib')
    
    if os.path.exists(model_file):
        print("\n✅ Found existing fixed models!")
        
        choice = input("\nRetrain with fixed data? (y/n): ").strip().lower()
        if choice == 'y':
            print("\n🔄 Retraining with fixed data...")
            all_models, full_data = train_all_fixed()
        else:
            print("\n📂 Loading existing models...")
            saved_data = joblib.load(model_file)
            all_models = saved_data['models']
            # Need fresh data for predictions
            print("   Loading fresh data...")
            poultry_df, economic_data = load_and_fix_data()
            full_data = create_fixed_dataset(poultry_df, economic_data)
    else:
        print("\n🆕 No existing models. Training with fixed data...")
        all_models, full_data = train_all_fixed()
    
    if not all_models:
        print("\n❌ No models trained")
        return
    
    # Interactive prediction
    print("\n" + "="*80)
    print("💼 PREDICTION INTERFACE")
    print("="*80)
    
    while True:
        print(f"\n🏙️  Cities: {', '.join(CITIES)}")
        city = input("Enter city (or 'exit'): ").strip()
        
        if city.lower() == 'exit':
            break
        
        if city not in CITIES:
            print("❌ Invalid city")
            continue
        
        date_str = input("Enter date (YYYY-MM-DD): ").strip()
        try:
            target_date = pd.to_datetime(date_str)
        except:
            print("❌ Invalid date")
            continue
        
        result = predict_fixed(city, target_date, all_models, full_data)
        
        if result is None:
            print("❌ Prediction failed")
            continue
        
        # Display
        print("\n" + "="*80)
        print(f"📊 PREDICTION - {city} ({target_date.strftime('%Y-%m-%d')})")
        print("="*80)
        
        if result['type'] == 'historical':
            print("\n📅 HISTORICAL DATA:")
            for price_type in PRICE_TYPES:
                pt = price_type.lower()
                if pt in result:
                    print(f"   {price_type}: Rs {result[pt]:.2f}")
        else:
            print(f"\n🔮 FUTURE PREDICTION (Days ahead: {result['days_ahead']})")
            if 'warning' in result:
                print(f"⚠️  {result['warning']}")
            
            print(f"\n💰 PREDICTED PRICES:")
            for price_type in PRICE_TYPES:
                pt = price_type.lower()
                if pt in result and isinstance(result[pt], dict):
                    pred = result[pt]
                    print(f"   {price_type}: Rs {pred['prediction']:.2f} (±{pred['mae']:.2f})")
                    print(f"      Accuracy: {pred['accuracy']:.1f}%")
            
            if 'economic_context' in result:
                print(f"\n📈 ECONOMIC CONTEXT:")
                econ = result['economic_context']
                if 'feed_price_50kg_rs' in econ:
                    print(f"   Feed: Rs {econ['feed_price_50kg_rs']:.2f}/50kg")
                if 'petrol_Pakistan' in econ:
                    print(f"   Petrol: Rs {econ['petrol_Pakistan']:.2f}/liter")
                if 'nbp_Average_Rate' in econ:
                    print(f"   USD: Rs {econ['nbp_Average_Rate']:.2f}")
        
        print("\n💡 Business advice: Use error range (±) for decision making")
        print("="*80)
    
    print("\n✅ Thank you!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopped")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
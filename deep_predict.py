import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

print("="*80)
print("🎯 ECONOMIC PREDICTOR V14.0 WITH ACCURACY METRICS")
print("="*80)

# ==================== CONFIGURATION ====================
DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Dataset configurations
DATASETS = {
    'feed': {
        'file': 'feed_price_multi_source.csv',
        'date_col': 'date',
        'target_cols': ['price_50kg_rs'],
        'freq': 'irregular',
        'forecast_unit': 'months',
        'max_forecast': 6
    },
    'nbp': {
        'file': 'nbp_official_rates.csv',
        'date_col': 'Date',
        'target_cols': ['TT_Buying', 'TT_Selling', 'Bill_Buying', 'Average_Rate'],
        'freq': 'daily',
        'forecast_unit': 'days',
        'max_forecast': 30
    },
    'inflation': {
        'file': 'pak_inflation_monthly.csv',
        'date_col': 'Date',
        'target_cols': ['Inflation_YoY'],
        'freq': 'monthly',
        'forecast_unit': 'months',
        'max_forecast': 12
    },
    'petrol': {
        'file': 'Petrol Price.csv',
        'date_col': 'Period End',
        'target_cols': ['Pakistan'],
        'freq': 'weekly',
        'forecast_unit': 'weeks',
        'max_forecast': 12
    }
}

# ==================== FIXED PETROL LOADER ====================
def load_petrol_dataset_fixed():
    """Fixed loader for petrol dataset - handles the unusual CSV structure"""
    config = DATASETS['petrol']
    file_path = os.path.join(DATA_DIR, config['file'])
    
    print(f"\n📊 Loading {config['file']} with fixed parser...")
    
    try:
        # Read the entire file to see its structure
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"   File has {len(lines)} lines")
        
        # Find the line with "Period End" - this is our header
        header_line_index = None
        for i, line in enumerate(lines):
            if 'Period End' in line:
                header_line_index = i
                break
        
        if header_line_index is None:
            print("❌ Could not find header line with 'Period End'")
            return None, None
        
        print(f"   Found header at line {header_line_index + 1}")
        
        # Get the header
        header = lines[header_line_index].strip().split(',')
        print(f"   Header columns: {len(header)}")
        
        # Find where 'Pakistan' is in the header
        pakistan_index = None
        for i, col in enumerate(header):
            if 'Pakistan' in col:
                pakistan_index = i
                break
        
        if pakistan_index is None:
            print("❌ Could not find 'Pakistan' in header")
            return None, None
        
        print(f"   'Pakistan' found at column index {pakistan_index}")
        
        # Now read the data starting from after the header
        data_lines = []
        date_index = 0  # 'Period End' is first column
        
        for i in range(header_line_index + 1, len(lines)):
            line = lines[i].strip()
            if line and not line.startswith('Weekly'):  # Skip the "Weekly,PKR" line
                parts = line.split(',')
                if len(parts) > max(date_index, pakistan_index):
                    # Extract just the date and Pakistan price
                    date_str = parts[date_index].strip()
                    pakistan_str = parts[pakistan_index].strip()
                    if date_str and pakistan_str:
                        data_lines.append([date_str, pakistan_str])
        
        print(f"   Found {len(data_lines)} data rows")
        
        # Create DataFrame
        df = pd.DataFrame(data_lines, columns=['Period End', 'Pakistan'])
        
        # Parse dates - handle format like "20-Nov-25"
        df['Period End'] = pd.to_datetime(df['Period End'], format='%d-%b-%y', errors='coerce')
        
        # Convert Pakistan price to numeric
        df['Pakistan'] = pd.to_numeric(df['Pakistan'], errors='coerce')
        
        # Clean up
        df = df.dropna(subset=['Period End', 'Pakistan'])
        df = df.sort_values('Period End').reset_index(drop=True)
        
        print(f"✅ Cleaned: {len(df)} records")
        print(f"📅 Date range: {df['Period End'].min().date()} to {df['Period End'].max().date()}")
        print(f"📊 Price range: Rs {df['Pakistan'].min():.2f} to Rs {df['Pakistan'].max():.2f}")
        print(f"📈 Last 5 prices: {df['Pakistan'].tail(5).tolist()}")
        
        return df, config
        
    except Exception as e:
        print(f"❌ Error loading petrol file: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

# ==================== DATA LOADING ====================
def load_dataset(dataset_name):
    """Load and clean dataset"""
    if dataset_name == 'petrol':
        return load_petrol_dataset_fixed()
    
    config = DATASETS[dataset_name]
    file_path = os.path.join(DATA_DIR, config['file'])
    
    print(f"\n📊 Loading {config['file']}...")
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return None, None
    
    try:
        # Load data
        df = pd.read_csv(file_path)
        
        print(f"   ✓ Loaded {len(df)} rows")
        
        # Clean column names
        df.columns = [str(col).strip() for col in df.columns]
        
        # Parse dates
        date_col = config['date_col']
        
        if dataset_name == 'nbp':
            df[date_col] = pd.to_datetime(df[date_col], format='%m/%d/%Y', errors='coerce')
        else:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        
        # Remove invalid dates
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        
        # Clean target columns
        for target_col in config['target_cols']:
            if target_col in df.columns:
                if df[target_col].dtype == object:
                    df[target_col] = df[target_col].replace(['-', '—', '', 'PKR', 'Rs.', 'Rs'], np.nan)
                df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        
        # For NBP, forward fill missing values
        if dataset_name == 'nbp':
            for col in config['target_cols']:
                if col in df.columns:
                    df[col] = df[col].ffill()
        
        # Remove rows with all NaN targets
        df = df.dropna(subset=config['target_cols'], how='all')
        
        print(f"✅ Cleaned: {len(df)} records")
        if len(df) > 0:
            print(f"📅 Date range: {df[date_col].min().date()} to {df[date_col].max().date()}")
            print(f"📊 Target range: {df[config['target_cols'][0]].min():.2f} to {df[config['target_cols'][0]].max():.2f}")
        
        return df, config
        
    except Exception as e:
        print(f"❌ Error loading file: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

# ==================== ENHANCED FEATURE ENGINEERING ====================
def create_features(df, config, target_col):
    """Create time-based and lag features"""
    if df is None or len(df) < 5:
        return None
    
    df = df.copy()
    date_col = config['date_col']
    
    # Basic time features
    df['year'] = df[date_col].dt.year
    df['month'] = df[date_col].dt.month
    df['day'] = df[date_col].dt.day
    df['day_of_week'] = df[date_col].dt.dayofweek
    df['day_of_year'] = df[date_col].dt.dayofyear
    df['quarter'] = df[date_col].dt.quarter
    df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(int)
    df['time_index'] = np.arange(len(df))
    
    # Cyclical features
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Lag features
    if config['freq'] == 'monthly':
        lags = [1, 2, 3, 6, 12]
    elif config['freq'] == 'weekly':
        lags = [1, 2, 4, 8, 13]
    elif config['freq'] == 'daily':
        lags = [1, 7, 14, 30, 60]
    else:
        lags = [1, 2, 3, 6]
    
    for lag in lags:
        if lag < len(df):
            df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Rolling statistics
    windows = [3, 7, 14] if len(df) > 14 else [3, 5]
    for window in windows:
        if window <= len(df):
            df[f'rolling_mean_{window}'] = df[target_col].rolling(window, min_periods=1).mean()
            df[f'rolling_std_{window}'] = df[target_col].rolling(window, min_periods=1).std()
            df[f'rolling_min_{window}'] = df[target_col].rolling(window, min_periods=1).min()
            df[f'rolling_max_{window}'] = df[target_col].rolling(window, min_periods=1).max()
    
    # Price change features
    df['price_change_1'] = df[target_col].pct_change(1)
    df['price_change_7'] = df[target_col].pct_change(7) if len(df) > 7 else np.nan
    
    # Fill NaN
    df = df.ffill().bfill().fillna(method='ffill').fillna(0)
    
    return df

# ==================== ENHANCED MODEL TRAINING ====================
def train_models(df, config, target_col):
    """Train multiple models and select best"""
    if df is None or len(df) < 20:
        print(f"⚠️  Not enough data: {len(df) if df is not None else 0} records")
        return None
    
    print(f"\n🤖 Training models for {target_col}...")
    print(f"   Dataset size: {len(df)} records")
    print(f"   Last value: {df[target_col].iloc[-1]:.2f}")
    
    # Create features
    df_features = create_features(df, config, target_col)
    if df_features is None:
        return None
    
    # Select ONLY numeric columns for features (exclude text, date, and target)
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target columns and any other unwanted columns
    exclude = config['target_cols'] + [target_col]
    feature_cols = [col for col in numeric_cols if col not in exclude]
    
    if len(feature_cols) == 0:
        print("❌ No valid features found")
        return None
    
    X = df_features[feature_cols].values
    y = df_features[target_col].values
    
    print(f"   Features: {len(feature_cols)} variables")
    
    # Time series split
    n_splits = min(5, max(2, len(df) // 10))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Enhanced models with better parameters
    models_to_test = {
        'Ridge': Ridge(alpha=0.1, random_state=42),
        'Lasso': Lasso(alpha=0.01, max_iter=5000, random_state=42),
        'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42),
        'RandomForest': RandomForestRegressor(
            n_estimators=200, 
            max_depth=15, 
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42, 
            n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=200, 
            max_depth=7, 
            learning_rate=0.05,
            min_samples_split=5,
            random_state=42
        ),
        'XGBoost': XGBRegressor(
            n_estimators=200, 
            max_depth=7, 
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42, 
            verbosity=0
        )
    }
    
    results = {}
    
    for name, model in models_to_test.items():
        try:
            # Time series cross-validation
            cv_scores = cross_val_score(model, X, y, cv=tscv, 
                                       scoring='neg_mean_absolute_error')
            
            # Train final model
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            # Calculate accuracy percentage
            mean_actual = np.mean(y_test)
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100 if np.all(y_test != 0) else np.nan
            
            # Cross-validation metrics
            cv_mae = -cv_scores.mean()
            cv_std = cv_scores.std()
            
            results[name] = {
                'model': model,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'mape': mape,
                'cv_mae': cv_mae,
                'cv_std': cv_std,
                'feature_cols': feature_cols
            }
            
            print(f"   {name:<20} MAE: {mae:>8.4f} | RMSE: {rmse:>8.4f} | R²: {r2:>6.4f} | MAPE: {mape:>6.2f}%")
            
        except Exception as e:
            print(f"   {name:<20} Failed: {str(e)[:50]}")
            continue
    
    if not results:
        print("❌ All models failed")
        return None
    
    # Select best model based on MAE
    best_name = min(results.keys(), key=lambda k: results[k]['mae'])
    best_result = results[best_name]
    
    print(f"\n✅ Best model: {best_name}")
    print(f"   MAE: {best_result['mae']:.4f}")
    print(f"   RMSE: {best_result['rmse']:.4f}")
    print(f"   R²: {best_result['r2']:.4f}")
    print(f"   MAPE: {best_result['mape']:.2f}%")
    print(f"   CV MAE: {best_result['cv_mae']:.4f} (±{best_result['cv_std']:.4f})")
    
    return {
        'best_model_name': best_name,
        'best_model': best_result['model'],
        'feature_cols': best_result['feature_cols'],
        'mae': best_result['mae'],
        'rmse': best_result['rmse'],
        'r2': best_result['r2'],
        'mape': best_result['mape'],
        'cv_mae': best_result['cv_mae'],
        'cv_std': best_result['cv_std']
    }

# ==================== ENHANCED PREDICTION ====================
def make_predictions(model_data, df, config, target_col, num_predictions):
    """Make future predictions with accuracy metrics"""
    if model_data is None:
        return []
    
    model = model_data['best_model']
    feature_cols = model_data['feature_cols']
    date_col = config['date_col']
    
    predictions = []
    current_date = df[date_col].max()
    df_work = df.copy()
    
    print(f"\n📊 Model Performance:")
    print(f"   Best Model: {model_data['best_model_name']}")
    print(f"   MAE: {model_data['mae']:.4f}")
    print(f"   RMSE: {model_data['rmse']:.4f}")
    print(f"   R² Score: {model_data['r2']:.4f}")
    print(f"   MAPE: {model_data['mape']:.2f}%")
    print(f"   CV MAE: {model_data['cv_mae']:.4f} (±{model_data['cv_std']:.4f})")
    
    for i in range(num_predictions):
        # Calculate next date
        if config['freq'] == 'monthly':
            next_date = current_date + pd.DateOffset(months=i+1)
        elif config['freq'] == 'weekly':
            next_date = current_date + pd.Timedelta(weeks=i+1)
        elif config['freq'] == 'daily':
            next_date = current_date + pd.Timedelta(days=i+1)
        else:
            next_date = current_date + pd.DateOffset(months=i+1)
        
        # Skip weekends for NBP
        if config['freq'] == 'daily' and next_date.dayofweek >= 5:
            predictions.append({
                'date': next_date,
                'prediction': None,
                'confidence': None,
                'note': 'Weekend - No trading',
                'model': model_data['best_model_name']
            })
            continue
        
        # Create new row
        new_row = pd.DataFrame({date_col: [next_date]})
        new_row[target_col] = df_work[target_col].iloc[-1]
        
        df_temp = pd.concat([df_work, new_row], ignore_index=True)
        df_temp_features = create_features(df_temp, config, target_col)
        
        if df_temp_features is None:
            break
        
        # Get features and make prediction
        try:
            X_pred = df_temp_features[feature_cols].iloc[-1:].values
            pred_value = model.predict(X_pred)[0]
            
            # Ensure reasonable predictions
            if pred_value < 0:
                pred_value = df_work[target_col].iloc[-1] * 1.01
            
            # Calculate confidence interval (simplified)
            last_5_values = df_work[target_col].iloc[-5:].values if len(df_work) >= 5 else df_work[target_col].values
            std_dev = np.std(last_5_values)
            confidence = max(0, min(100, 100 - (std_dev / pred_value * 100))) if pred_value != 0 else 80
            
            predictions.append({
                'date': next_date,
                'prediction': float(pred_value),
                'confidence': float(confidence),
                'note': None,
                'model': model_data['best_model_name'],
                'mae': model_data['mae'],
                'r2': model_data['r2'],
                'mape': model_data['mape']
            })
            
            # Update working df
            df_work = df_temp.copy()
            df_work.loc[df_work.index[-1], target_col] = pred_value
            
        except Exception as e:
            print(f"   ⚠️  Prediction {i+1} failed: {str(e)[:100]}")
            break
    
    return predictions

# ==================== TRAINING ====================
def train_all_datasets():
    """Train all datasets"""
    print("\n" + "="*80)
    print("🎯 TRAINING ALL DATASETS")
    print("="*80)
    
    all_trained = {}
    
    for dataset_name in DATASETS.keys():
        print(f"\n{'='*80}")
        print(f"📦 DATASET: {dataset_name.upper()}")
        print(f"{'='*80}")
        
        df, config = load_dataset(dataset_name)
        
        if df is None or len(df) < 20:
            print(f"⚠️  Skipping {dataset_name} - insufficient data")
            continue
        
        dataset_models = {}
        
        for target_col in config['target_cols']:
            if target_col not in df.columns:
                print(f"⚠️  Column {target_col} not found")
                continue
            
            df_clean = df.dropna(subset=[target_col])
            
            if len(df_clean) < 20:
                print(f"⚠️  Not enough data for {target_col}")
                continue
            
            model_data = train_models(df_clean, config, target_col)
            
            if model_data:
                dataset_models[target_col] = model_data
        
        if dataset_models:
            all_trained[dataset_name] = {
                'models': dataset_models,
                'df': df,
                'config': config,
                'trained_at': datetime.now().isoformat()
            }
            print(f"\n✅ Successfully trained {dataset_name.upper()}")
        else:
            print(f"❌ Failed to train {dataset_name.upper()}")
    
    if all_trained:
        model_file = os.path.join(MODEL_DIR, 'economic_models_v14.joblib')
        joblib.dump(all_trained, model_file, compress=3)
        print(f"\n💾 Saved {len(all_trained)} dataset(s) to: {model_file}")
        
        print("\n" + "="*80)
        print("📊 TRAINING SUMMARY")
        print("="*80)
        for ds_name, ds_data in all_trained.items():
            print(f"\n{ds_name.upper()}:")
            for target, model_info in ds_data['models'].items():
                print(f"  {target:<25} MAE: {model_info['mae']:>8.4f} | R²: {model_info['r2']:>6.4f} | "
                      f"MAPE: {model_info['mape']:>6.2f}% | {model_info['best_model_name']}")
        print("="*80)
    else:
        print("\n❌ No datasets were successfully trained")
    
    return all_trained

# ==================== ENHANCED INTERACTIVE ====================
def run_interactive_predictions(all_trained):
    """Interactive prediction mode with enhanced display"""
    print("\n" + "="*80)
    print("💡 INTERACTIVE PREDICTION MODE WITH ACCURACY METRICS")
    print("="*80)
    
    if not all_trained:
        print("❌ No trained models available")
        return
    
    while True:
        print("\n📊 AVAILABLE DATASETS:")
        print("-" * 80)
        
        datasets = list(all_trained.keys())
        for i, name in enumerate(datasets, 1):
            targets = list(all_trained[name]['models'].keys())
            last_date = all_trained[name]['df'][all_trained[name]['config']['date_col']].max().date()
            print(f"{i}. {name.upper():<15} ({len(targets)} target(s)) | Last date: {last_date}")
        
        print("0. EXIT")
        print("-" * 80)
        
        choice = input("\n📝 Select dataset (number): ").strip()
        
        if choice == '0':
            break
        
        try:
            idx = int(choice) - 1
            if idx < 0 or idx >= len(datasets):
                print("❌ Invalid selection")
                continue
            
            dataset_name = datasets[idx]
            dataset_data = all_trained[dataset_name]
            config = dataset_data['config']
            df = dataset_data['df']
            
            # Special handling for feed dataset
            if dataset_name == 'feed':
                if 'feed_number' in df.columns and 'feed_name' in df.columns:
                    print(f"\n📋 Available Feed Types:")
                    print("-" * 60)
                    feeds = df[['feed_number', 'feed_name']].drop_duplicates().sort_values('feed_number')
                    for _, row in feeds.iterrows():
                        last_price = df[df['feed_number'] == row['feed_number']]['price_50kg_rs'].iloc[-1]
                        print(f"   {row['feed_number']:<10} {row['feed_name']:<40} Last: Rs {last_price:.2f}")
                    print("-" * 60)
                    
                    feed_choice = input("\n📝 Enter feed number (e.g., 11, 14-S2): ").strip()
                    df = df[df['feed_number'] == feed_choice]
                    
                    if len(df) == 0:
                        print("❌ No data for this feed")
                        continue
                    
                    feed_name = df['feed_name'].iloc[0]
                    last_price = df['price_50kg_rs'].iloc[-1]
                    print(f"   ✓ Selected: {feed_name}")
                    print(f"   ✓ Last price: Rs {last_price:.2f}")
            
            print(f"\n{'='*80}")
            print(f"📊 PREDICTION FOR: {dataset_name.upper()}")
            print(f"{'='*80}")
            print(f"   Data ends: {df[config['date_col']].max().date()}")
            print(f"   Frequency: {config['freq']}")
            
            targets = list(dataset_data['models'].keys())
            
            # Select targets
            if len(targets) > 1:
                print(f"\n📝 Available targets:")
                print("-" * 60)
                for i, target in enumerate(targets, 1):
                    last_val = df[target].dropna().iloc[-1] if len(df[target].dropna()) > 0 else "N/A"
                    model_perf = dataset_data['models'][target]
                    print(f"   {i}. {target:<20} Last: {last_val:>10.2f} | MAE: {model_perf['mae']:>8.4f} | R²: {model_perf['r2']:>6.4f}")
                print("-" * 60)
                
                target_choice = input("\n📝 Select target (number or 'all'): ").strip()
                
                if target_choice.lower() == 'all':
                    selected_targets = targets
                else:
                    t_idx = int(target_choice) - 1
                    selected_targets = [targets[t_idx]]
            else:
                selected_targets = targets
            
            # Number of predictions
            print(f"\n📅 How many {config['forecast_unit']} to predict? (1-{config['max_forecast']})")
            num_pred = int(input("   Number: "))
            num_pred = max(1, min(num_pred, config['max_forecast']))
            
            # Make predictions for each selected target
            for target_col in selected_targets:
                print(f"\n{'='*60}")
                print(f"📈 GENERATING PREDICTIONS FOR: {target_col}")
                print(f"{'='*60}")
                
                model_data = dataset_data['models'][target_col]
                predictions = make_predictions(model_data, df, config, target_col, num_pred)
                
                if not predictions:
                    print("❌ Failed to generate predictions")
                    continue
                
                # Display predictions with accuracy metrics
                print(f"\n📊 PREDICTIONS FOR {target_col}:")
                print("-" * 100)
                print(f"{'Date':<12} {'Predicted':<12} {'Confidence':<12} {'Change %':<10} {'MAE':<10} {'R²':<8} {'Model':<15}")
                print("-" * 100)
                
                last_actual = df[target_col].iloc[-1] if len(df) > 0 else None
                
                for i, pred in enumerate(predictions):
                    date_str = pred['date'].strftime('%Y-%m-%d')
                    
                    if pred['prediction'] is not None:
                        # Calculate percentage change
                        if last_actual and last_actual != 0:
                            pct_change = ((pred['prediction'] / last_actual) - 1) * 100
                        else:
                            pct_change = 0
                        
                        change_symbol = "▲" if pct_change > 0 else "▼" if pct_change < 0 else "•"
                        
                        print(f"{date_str:<12} {pred['prediction']:<12.2f} {pred['confidence']:<11.0f}% "
                              f"{change_symbol} {pct_change:<8.2f}% {pred['mae']:<10.4f} {pred['r2']:<8.4f} {pred['model']:<15}")
                    else:
                        print(f"{date_str:<12} {'N/A':<12} {'N/A':<12} {'N/A':<10} {'N/A':<10} {'N/A':<8} {pred['note']:<15}")
                
                # Statistics with accuracy metrics
                valid_preds = [p['prediction'] for p in predictions if p['prediction'] is not None]
                if valid_preds:
                    print(f"\n📊 PREDICTION SUMMARY:")
                    print(f"   Number of predictions: {len(valid_preds)}")
                    print(f"   Average predicted value: {np.mean(valid_preds):.2f}")
                    print(f"   Predicted range: {min(valid_preds):.2f} to {max(valid_preds):.2f}")
                    
                    if last_actual and len(valid_preds) > 0:
                        total_change = valid_preds[-1] - last_actual
                        total_pct_change = ((valid_preds[-1] / last_actual) - 1) * 100
                        print(f"   Total change: {total_change:+.2f}")
                        print(f"   Total % change: {total_pct_change:+.2f}%")
                    
                    print(f"\n📊 MODEL ACCURACY METRICS:")
                    print(f"   Mean Absolute Error (MAE): {model_data['mae']:.4f}")
                    print(f"   Root Mean Squared Error (RMSE): {model_data['rmse']:.4f}")
                    print(f"   R² Score: {model_data['r2']:.4f}")
                    print(f"   Mean Absolute Percentage Error (MAPE): {model_data['mape']:.2f}%")
                    print(f"   Cross-Validation MAE: {model_data['cv_mae']:.4f} (±{model_data['cv_std']:.4f})")
                    
                    # Accuracy assessment
                    if model_data['mape'] < 5:
                        accuracy_rating = "EXCELLENT ⭐⭐⭐⭐⭐"
                    elif model_data['mape'] < 10:
                        accuracy_rating = "VERY GOOD ⭐⭐⭐⭐"
                    elif model_data['mape'] < 20:
                        accuracy_rating = "GOOD ⭐⭐⭐"
                    elif model_data['mape'] < 30:
                        accuracy_rating = "FAIR ⭐⭐"
                    else:
                        accuracy_rating = "POOR ⭐"
                    
                    print(f"\n🎯 ACCURACY RATING: {accuracy_rating}")
            
            # Save option
            save = input(f"\n💾 Save {target_col} predictions to CSV? (y/n): ").strip().lower()
            if save == 'y':
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"predictions_{dataset_name}_{target_col}_{timestamp}.csv"
                
                # Create DataFrame with all prediction details
                pred_df = pd.DataFrame(predictions)
                if len(pred_df) > 0:
                    # Add accuracy metrics
                    pred_df['model_mae'] = model_data['mae']
                    pred_df['model_rmse'] = model_data['rmse']
                    pred_df['model_r2'] = model_data['r2']
                    pred_df['model_mape'] = model_data['mape']
                    pred_df['last_actual_value'] = last_actual
                    
                    pred_df.to_csv(filename, index=False)
                    print(f"✅ Saved to: {filename}")
                    print(f"   Total predictions: {len(pred_df)}")
        
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
        
        cont = input("\n🔄 Predict another dataset? (y/n): ").strip().lower()
        if cont != 'y':
            break
    
    print("\n" + "="*80)
    print("✅ Thank you for using the Economic Predictor!")
    print("="*80)

# ==================== FIXED MAIN FUNCTION ====================
def main():
    """Main program"""
    print("\n🎯 ENHANCED ECONOMIC PREDICTOR WITH ACCURACY METRICS")
    print("="*60)
    
    # Create models directory if not exists
    os.makedirs('models', exist_ok=True)
    
    model_file = os.path.join(MODEL_DIR, 'economic_models_v14.joblib')
    
    if os.path.exists(model_file):
        try:
            all_trained = joblib.load(model_file)
            print(f"✅ Found {len(all_trained)} trained dataset(s)")
            
            for name, data in all_trained.items():
                targets = list(data['models'].keys())
                last_date = data['df'][data['config']['date_col']].max().date()
                print(f"   • {name.upper():<12}: {len(targets)} targets | Last data: {last_date}")
            
            print("\n📋 OPTIONS:")
            print("1. Use existing models")
            print("2. Retrain all datasets")
            print("3. Exit")
            
            choice = input("\nSelect option (1-3): ").strip()
            
            if choice == '1':
                run_interactive_predictions(all_trained)
            elif choice == '2':
                print("\n🔄 Training all datasets from scratch...")
                all_trained = train_all_datasets()
                if all_trained:
                    run_interactive_predictions(all_trained)
            else:
                print("👋 Goodbye!")
        
        except Exception as e:
            print(f"❌ Error loading models: {str(e)}")
            print("🔄 Training from scratch...")
            all_trained = train_all_datasets()
            if all_trained:
                run_interactive_predictions(all_trained)
    else:
        print("📝 No existing models found")
        print("\n📋 OPTIONS:")
        print("1. Train all datasets")
        print("2. Exit")
        
        choice = input("\nSelect option (1-2): ").strip()
        
        if choice == '1':
            all_trained = train_all_datasets()
            if all_trained:
                run_interactive_predictions(all_trained)
        else:
            print("👋 Goodbye!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Program interrupted")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
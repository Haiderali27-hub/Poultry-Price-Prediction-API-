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
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from scipy import signal

print("="*80)
print("🎯 COMPLETE ECONOMIC PREDICTOR V14.0")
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

# ==================== DATA LOADING ====================
def load_dataset(dataset_name):
    """Load and clean dataset"""
    config = DATASETS[dataset_name]
    file_path = os.path.join(DATA_DIR, config['file'])
    
    print(f"\n📊 Loading {config['file']}...")
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        print(f"   Expected location: {os.path.abspath(file_path)}")
        return None, None
    
    try:
        # Load data
        if dataset_name == 'petrol':
            # Petrol file has units in second row, skip it
            df = pd.read_csv(file_path, skiprows=[1])
            
            # Clean column names first
            df.columns = [str(col).strip() for col in df.columns]
            
            # Keep only Period End and Pakistan columns
            if 'Period End' in df.columns and 'Pakistan' in df.columns:
                df = df[['Period End', 'Pakistan']].copy()
            else:
                print(f"❌ Required columns not found. Available: {list(df.columns)}")
                return None, None
            
            # Clean Pakistan column BEFORE date parsing
            if df['Pakistan'].dtype == object:
                df['Pakistan'] = df['Pakistan'].astype(str).str.replace('PKR', '', regex=False)
                df['Pakistan'] = df['Pakistan'].str.replace('Rs.', '', regex=False)
                df['Pakistan'] = df['Pakistan'].str.replace('Rs', '', regex=False)
                df['Pakistan'] = df['Pakistan'].str.strip()
                # Remove empty strings and 'Weekly'
                df['Pakistan'] = df['Pakistan'].replace(['', 'Weekly', 'nan', 'PKR'], np.nan)
            df['Pakistan'] = pd.to_numeric(df['Pakistan'], errors='coerce')
            
            # Remove rows where Pakistan price is NaN
            df = df.dropna(subset=['Pakistan'])
            
            print(f"   ✓ Loaded {len(df)} rows")
        else:
            df = pd.read_csv(file_path)
            print(f"   ✓ Loaded {len(df)} rows")
        
        # Clean column names
        df.columns = [str(col).strip() for col in df.columns]
        
        # Parse dates
        date_col = config['date_col']
        if dataset_name == 'nbp':
            df[date_col] = pd.to_datetime(df[date_col], format='%m/%d/%Y', errors='coerce')
        elif dataset_name == 'petrol':
            # Petrol format: 20-Nov-25 (day-month-2digit year)
            df[date_col] = pd.to_datetime(df[date_col], format='%d-%b-%y', errors='coerce')
        else:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        
        # Remove invalid dates
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        
        # Clean target columns (for non-petrol datasets)
        if dataset_name != 'petrol':
            for target_col in config['target_cols']:
                if target_col in df.columns:
                    if df[target_col].dtype == object:
                        # Remove currency symbols and dashes
                        df[target_col] = df[target_col].astype(str).str.replace('PKR', '').str.replace('Rs.', '').str.replace('Rs', '')
                        df[target_col] = df[target_col].str.replace('-', '').str.replace('—', '').str.strip()
                        df[target_col] = df[target_col].replace(['', 'nan'], np.nan)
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
        
        return df, config
        
    except Exception as e:
        print(f"❌ Error loading file: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

# ==================== FEATURE ENGINEERING ====================
def create_features(df, config, target_col):
    """Create comprehensive time-based and lag features"""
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
    
    # More comprehensive lag features based on frequency
    if config['freq'] == 'monthly':
        lags = [1, 2, 3, 4, 5, 6, 9, 12, 18, 24]  # Extended for inflation
        windows = [3, 6, 12, 24]
    elif config['freq'] == 'weekly':
        lags = [1, 2, 3, 4, 6, 8, 12, 26, 52]  # Full year patterns
        windows = [4, 12, 26, 52]
    elif config['freq'] == 'daily':
        lags = [1, 2, 3, 7, 14, 21, 30, 60, 90]  # Quarterly patterns
        windows = [7, 14, 30, 60, 90]
    else:
        lags = [1, 2, 3, 6, 12]
        windows = [3, 6, 12]
    
    # Lag features
    for lag in lags:
        if lag < len(df):
            df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Rolling statistics (mean, std, min, max)
    for window in windows:
        if window <= len(df):
            df[f'rolling_mean_{window}'] = df[target_col].rolling(window, min_periods=1).mean()
            df[f'rolling_std_{window}'] = df[target_col].rolling(window, min_periods=1).std()
            df[f'rolling_min_{window}'] = df[target_col].rolling(window, min_periods=1).min()
            df[f'rolling_max_{window}'] = df[target_col].rolling(window, min_periods=1).max()
    
    # Rate of change features
    df['pct_change_1'] = df[target_col].pct_change(1).fillna(0)
    df['pct_change_3'] = df[target_col].pct_change(3).fillna(0)
    
    # Exponential weighted moving average (more weight on recent)
    df['ewm_7'] = df[target_col].ewm(span=7, adjust=False).mean()
    df['ewm_30'] = df[target_col].ewm(span=30, adjust=False).mean()
    
    # Seasonal decomposition features (cyclical patterns)
    if len(df) >= 12:
        df['month_avg'] = df.groupby('month')[target_col].transform('mean')
        df['quarter_avg'] = df.groupby('quarter')[target_col].transform('mean')
    
    # Trend component (linear detrending)
    from scipy import signal
    if len(df) > 10:
        detrended = signal.detrend(df[target_col].values)
        df['detrended'] = detrended
    
    # Fill NaN
    df = df.ffill().bfill().fillna(0)
    
    return df

# ==================== MODEL TRAINING ====================
def train_models(df, config, target_col):
    """Train multiple models and select best"""
    if df is None or len(df) < 20:
        print(f"⚠️  Not enough data: {len(df) if df is not None else 0} records")
        return None
    
    print(f"\n🤖 Training models for {target_col}...")
    print(f"   Dataset size: {len(df)} records")
    
    # Create features
    df_features = create_features(df, config, target_col)
    if df_features is None:
        return None
    
    # Select ONLY numeric columns for features
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target columns
    exclude = config['target_cols'] + [target_col]
    feature_cols = [col for col in numeric_cols if col not in exclude]
    
    if len(feature_cols) == 0:
        print("❌ No valid features found")
        return None
    
    X = df_features[feature_cols].values
    y = df_features[target_col].values
    
    print(f"   Features: {len(feature_cols)}")
    
    # Train/test split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Models - Using more sophisticated configurations
    models_to_test = {
        'Ridge': Ridge(alpha=0.1),  # Lower alpha for less regularization
        'Lasso': Lasso(alpha=0.1, max_iter=5000),
        'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.3, max_iter=5000),
        'RandomForest': RandomForestRegressor(
            n_estimators=200, 
            max_depth=15, 
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42, 
            n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=200, 
            max_depth=7, 
            learning_rate=0.05,
            subsample=0.8,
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
            # Train
            model.fit(X_train, y_train)
            
            # Evaluate on test set
            y_pred_test = model.predict(X_test)
            mae_test = mean_absolute_error(y_test, y_pred_test)
            r2_test = r2_score(y_test, y_pred_test)
            
            # Calculate accuracy (as percentage)
            mape_test = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
            accuracy_test = 100 - mape_test
            
            results[name] = {
                'model': model,
                'mae_test': mae_test,
                'r2_test': r2_test,
                'accuracy_test': accuracy_test,
                'feature_cols': feature_cols,
                'y_test': y_test,
                'y_pred_test': y_pred_test
            }
            
            print(f"   {name:<20} MAE: {mae_test:>8.4f} | R²: {r2_test:>6.4f} | Accuracy: {accuracy_test:>5.2f}%")
            
        except Exception as e:
            print(f"   {name:<20} Failed: {str(e)[:50]}")
            continue
    
    if not results:
        print("❌ All models failed")
        return None
    
    # Select best based on MAE
    best_name = min(results.keys(), key=lambda k: results[k]['mae_test'])
    best_result = results[best_name]
    
    print(f"\n✅ Best model: {best_name}")
    print(f"   MAE (Test): {best_result['mae_test']:.4f}")
    print(f"   R² (Test): {best_result['r2_test']:.4f}")
    print(f"   Accuracy: {best_result['accuracy_test']:.2f}%")
    
    # SHOW VALIDATION: Compare last 10 actual vs predicted
    print(f"\n🔍 VALIDATION - Last 10 Test Predictions vs Actual:")
    print(f"   {'Actual':<12} {'Predicted':<12} {'Error':<12} {'% Error':<12}")
    y_test_sample = best_result['y_test'][-10:]
    y_pred_sample = best_result['y_pred_test'][-10:]
    total_error_pct = 0
    for actual, pred in zip(y_test_sample, y_pred_sample):
        error = abs(actual - pred)
        pct_error = (error / actual * 100) if actual != 0 else 0
        total_error_pct += pct_error
        print(f"   {actual:<12.2f} {pred:<12.2f} {error:<12.2f} {pct_error:<12.4f}%")
    avg_error_pct = total_error_pct / len(y_test_sample)
    print(f"   Average % Error: {avg_error_pct:.4f}% | Accuracy: {100 - avg_error_pct:.2f}%")
    
    return {
        'best_model_name': best_name,
        'best_model': best_result['model'],
        'feature_cols': best_result['feature_cols'],
        'mae': best_result['mae_test'],
        'r2': best_result['r2_test'],
        'accuracy': best_result['accuracy_test']
    }

# ==================== PREDICTION ====================
def make_predictions(model_data, df, config, target_col, num_predictions):
    """Make future predictions with confidence intervals"""
    if model_data is None:
        return []
    
    model = model_data['best_model']
    feature_cols = model_data['feature_cols']
    date_col = config['date_col']
    model_mae = model_data['mae']
    model_accuracy = model_data['accuracy']
    
    predictions = []
    current_date = df[date_col].max()
    df_work = df.copy()
    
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
                'confidence_lower': None,
                'confidence_upper': None,
                'mae': None,
                'accuracy': None,
                'note': 'Weekend - No trading'
            })
            continue
        
        # Create new row
        new_row = pd.DataFrame({date_col: [next_date]})
        new_row[target_col] = df_work[target_col].iloc[-1]
        
        df_temp = pd.concat([df_work, new_row], ignore_index=True)
        df_temp_features = create_features(df_temp, config, target_col)
        
        if df_temp_features is None:
            break
        
        # Get features
        try:
            X_pred = df_temp_features[feature_cols].iloc[-1:].values
            pred_value = model.predict(X_pred)[0]
            
            if pred_value < 0:
                pred_value = df_work[target_col].iloc[-1] * 1.01
            
            # Calculate confidence interval (prediction ± MAE)
            confidence_lower = pred_value - model_mae
            confidence_upper = pred_value + model_mae
            
            predictions.append({
                'date': next_date,
                'prediction': float(pred_value),
                'confidence_lower': float(confidence_lower),
                'confidence_upper': float(confidence_upper),
                'mae': float(model_mae),
                'accuracy': float(model_accuracy),
                'note': None
            })
            
            # Update working df
            df_work = df_temp.copy()
            df_work.loc[df_work.index[-1], target_col] = pred_value
            
        except Exception as e:
            print(f"   Warning: Prediction failed - {str(e)}")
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
        print(f"\n{'='*60}")
        print(f"📦 DATASET: {dataset_name.upper()}")
        print(f"{'='*60}")
        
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
        
        print("\n📊 TRAINING SUMMARY:")
        print("-" * 80)
        for ds_name, ds_data in all_trained.items():
            print(f"\n{ds_name.upper()}:")
            for target, model_info in ds_data['models'].items():
                print(f"  {target:<25} MAE: {model_info['mae']:>8.4f} | Accuracy: {model_info['accuracy']:>5.2f}% | {model_info['best_model_name']}")
        print("-" * 80)
    else:
        print("\n❌ No datasets were successfully trained")
    
    return all_trained

# ==================== INTERACTIVE ====================
def run_interactive_predictions(all_trained):
    """Interactive prediction mode"""
    print("\n" + "="*80)
    print("💡 INTERACTIVE PREDICTION MODE")
    print("="*80)
    
    if not all_trained:
        print("❌ No trained models available")
        return
    
    while True:
        print("\n📊 AVAILABLE DATASETS:")
        print("-" * 60)
        
        datasets = list(all_trained.keys())
        for i, name in enumerate(datasets, 1):
            targets = list(all_trained[name]['models'].keys())
            print(f"{i}. {name.upper():<15} ({len(targets)} target(s))")
        
        print("0. EXIT")
        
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
            
            # Feed dataset - select feed type
            if dataset_name == 'feed':
                if 'feed_number' in df.columns and 'feed_name' in df.columns:
                    print(f"\n📋 Available Feed Types:")
                    feeds = df[['feed_number', 'feed_name']].drop_duplicates().sort_values('feed_number')
                    for _, row in feeds.iterrows():
                        print(f"   {row['feed_number']}: {row['feed_name']}")
                    
                    feed_choice = input("\n📝 Enter feed number (e.g., 11, 14-S2): ").strip()
                    df = df[df['feed_number'] == feed_choice]
                    
                    if len(df) == 0:
                        print("❌ No data for this feed")
                        continue
                    
                    print(f"   ✓ Selected: {df['feed_name'].iloc[0]}")
                    print(f"   ✓ Last price: Rs {df['price_50kg_rs'].iloc[-1]:.2f}")
            
            print(f"\n📊 PREDICTION FOR: {dataset_name.upper()}")
            print(f"   Data ends: {df[config['date_col']].max().date()}")
            
            targets = list(dataset_data['models'].keys())
            
            # Select targets
            if len(targets) > 1:
                print("\n📝 Available targets:")
                for i, target in enumerate(targets, 1):
                    last_val = df[target].dropna().iloc[-1]
                    model_info = dataset_data['models'][target]
                    print(f"   {i}. {target}: {last_val:.2f} (Model Accuracy: {model_info['accuracy']:.2f}%)")
                
                target_choice = input("\n📝 Select target (number or 'all'): ").strip()
                
                if target_choice.lower() == 'all':
                    selected_targets = targets
                else:
                    t_idx = int(target_choice) - 1
                    selected_targets = [targets[t_idx]]
            else:
                selected_targets = targets
            
            # Number of predictions
            print(f"\n   How many {config['forecast_unit']} to predict? (1-{config['max_forecast']})")
            num_pred = int(input("   Number: "))
            num_pred = max(1, min(num_pred, config['max_forecast']))
            
            # Make predictions
            for target_col in selected_targets:
                print(f"\n📈 Generating {num_pred} predictions for {target_col}...")
                
                model_data = dataset_data['models'][target_col]
                predictions = make_predictions(model_data, df, config, target_col, num_pred)
                
                if not predictions:
                    print("❌ Failed to generate predictions")
                    continue
                
                # Display
                print(f"\n📊 PREDICTIONS FOR {target_col}:")
                print(f"   Model: {model_data['best_model_name']} | Accuracy: {model_data['accuracy']:.2f}% | Error: ±{model_data['mae']:.4f}")
                
                # Check if accuracy meets minimum threshold
                if model_data['accuracy'] < 95.0:
                    print(f"\n   ⚠️  WARNING: Accuracy {model_data['accuracy']:.2f}% is below 95%")
                    print(f"   ⚠️  This means predictions may vary by ±{100-model_data['accuracy']:.2f}%")
                    print(f"   ⚠️  Use with caution for critical decisions!")
                    
                    proceed = input(f"\n   Continue with predictions? (y/n): ").strip().lower()
                    if proceed != 'y':
                        print("   Skipping predictions for this target.")
                        continue
                
                print("-" * 80)
                print(f"{'Date':<15} {'Predicted Value':<20} {'Error Margin':<20} {'Accuracy':<15}")
                print("-" * 80)
                
                for pred in predictions:
                    date_str = pred['date'].strftime('%Y-%m-%d')
                    if pred['prediction'] is not None:
                        print(f"{date_str:<15} {pred['prediction']:<20.2f} ±{pred['mae']:<19.4f} {pred['accuracy']:<14.2f}%")
                    else:
                        print(f"{date_str:<15} {'N/A':<20} {'N/A':<20} {pred['note']}")
            
            # Save
            save = input("\n💾 Save predictions to CSV? (y/n): ").strip().lower()
            if save == 'y':
                filename = f"predictions_{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                pd.DataFrame(predictions).to_csv(filename, index=False)
                print(f"✅ Saved to: {filename}")
        
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
        
        cont = input("\n🔄 Predict another dataset? (y/n): ").strip().lower()
        if cont != 'y':
            break
    
    print("\n✅ Thank you for using the Economic Predictor!")

# ==================== MAIN ====================
def main():
    """Main program"""
    print("\n🎯 COMPLETE ECONOMIC PREDICTOR")
    print("="*40)
    
    model_file = os.path.join(MODEL_DIR, 'economic_models_v14.joblib')
    
    if os.path.exists(model_file):
        try:
            all_trained = joblib.load(model_file)
            print(f"✅ Found {len(all_trained)} trained dataset(s)")
            
            for name in all_trained.keys():
                targets = list(all_trained[name]['models'].keys())
                print(f"   • {name.upper()}: {len(targets)} target(s)")
            
            print("\nOptions:")
            print("1. Use existing models")
            print("2. Retrain all datasets")
            print("3. Exit")
            
            choice = input("\nSelect option (1-3): ").strip()
            
            if choice == '1':
                run_interactive_predictions(all_trained)
            elif choice == '2':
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
        print("\nOptions:")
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
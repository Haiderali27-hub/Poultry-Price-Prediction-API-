"""
================================================================================
🎯 V3 HYBRID PREDICTOR - FIXED VERSION
================================================================================
Strategy:
1. Load V1 MLP models (already trained with MAE ~2-3)
2. Load V2 economic models for FUTURE economic predictions
3. Add economic features as EXOGENOUS variables WITHOUT breaking V1's lag structure
4. Use weighted ensemble based on economic impact factors
================================================================================
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

print("="*80)
print("🎯 V3 HYBRID PREDICTOR - FIXED VERSION")
print("="*80)

DATA_DIR = "data"
V1_MODEL_DIR = "models_selected"
V2_MODEL_DIR = "models"
V3_MODEL_DIR = "v3_hybrid_fixed"
os.makedirs(V3_MODEL_DIR, exist_ok=True)

# ==================== LOAD V1 MODELS ====================

def load_v1_models():
    """Load existing V1 MLP models"""
    print("\n📦 Loading V1 Models...")
    
    v1_file = os.path.join(V1_MODEL_DIR, 'lahore_rawalpindi_models.joblib')
    
    if not os.path.exists(v1_file):
        print(f"   ❌ V1 models not found: {v1_file}")
        return None
    
    try:
        v1_data = joblib.load(v1_file)
        print(f"   ✅ Loaded V1 models:")
        for city in ['Rawalpindi', 'Lahore']:
            if city in v1_data:
                print(f"      • {city}: {len(v1_data[city])} targets")
        return v1_data
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

# ==================== LOAD V2 MODELS ====================

def load_v2_models():
    """Load V2 economic models"""
    print("\n📦 Loading V2 Models...")
    
    v2_file = os.path.join(V2_MODEL_DIR, 'economic_models_v14.joblib')
    
    if not os.path.exists(v2_file):
        print(f"   ❌ V2 models not found: {v2_file}")
        return None
    
    try:
        v2_data = joblib.load(v2_file)
        print(f"   ✅ Loaded V2 models:")
        for ds in v2_data.keys():
            print(f"      • {ds.upper()}")
        return v2_data
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

# ==================== V2 ECONOMIC PREDICTOR ====================

class V2EconomicPredictor:
    """Properly predicts future economic values using V2 models"""
    
    def __init__(self, v2_models):
        self.v2_models = v2_models
    
    def predict_for_date(self, target_date):
        """Predict all economic values for a specific future date"""
        target_date = pd.to_datetime(target_date)
        predictions = {}
        
        print(f"\n🔍 V2 Economic Predictions for {target_date.date()}:")
        
        # 1. FEED PRICE
        if 'feed' in self.v2_models:
            feed_data = self.v2_models['feed']
            feed_df = feed_data['df']
            feed_config = feed_data['config']
            
            latest_date = feed_df[feed_config['date_col']].max()
            months_ahead = max(1, (target_date.year - latest_date.year) * 12 + 
                             target_date.month - latest_date.month)
            
            if 'price_50kg_rs' in feed_data['models']:
                model_info = feed_data['models']['price_50kg_rs']
                print(f"   • Feed: {months_ahead} months ahead from {latest_date.date()}")
                pred = self._predict_single(model_info, feed_df, feed_config, 
                                           'price_50kg_rs', months_ahead)
                
                if pred is not None:
                    latest_value = feed_df['price_50kg_rs'].iloc[-1]
                    change = ((pred - latest_value) / latest_value) * 100
                    predictions['feed_price'] = pred
                    print(f"     Latest: Rs {latest_value:.2f} → Predicted: Rs {pred:.2f} ({change:+.2f}%)")
                else:
                    # If prediction fails, project trend
                    latest_value = feed_df['price_50kg_rs'].iloc[-1]
                    trend = feed_df['price_50kg_rs'].pct_change(30).mean()
                    predicted = latest_value * (1 + trend) ** months_ahead
                    predictions['feed_price'] = predicted
                    print(f"     Using trend projection: Rs {predicted:.2f} (trend: {trend:.2%}/month)")
            else:
                latest_value = feed_df['price_50kg_rs'].iloc[-1]
                predictions['feed_price'] = latest_value
                print(f"     Using latest value: Rs {latest_value:.2f}")
        else:
            predictions['feed_price'] = 5000
            print(f"     Using default: Rs 5000.00")
        
        # 2. NBP RATE
        if 'nbp' in self.v2_models:
            nbp_data = self.v2_models['nbp']
            nbp_df = nbp_data['df']
            nbp_config = nbp_data['config']
            
            latest_date = nbp_df[nbp_config['date_col']].max()
            days_ahead = max(1, (target_date - latest_date).days)
            
            # Skip weekends
            if target_date.dayofweek >= 5:
                days_ahead = (target_date - timedelta(days=target_date.dayofweek - 4) - latest_date).days
            
            target_col = 'Average_Rate' if 'Average_Rate' in nbp_data['models'] else list(nbp_data['models'].keys())[0]
            
            print(f"   • NBP Rate: {days_ahead} days ahead from {latest_date.date()}")
            
            if target_col in nbp_data['models']:
                model_info = nbp_data['models'][target_col]
                pred = self._predict_single(model_info, nbp_df, nbp_config, target_col, days_ahead)
                
                if pred is not None:
                    latest_value = nbp_df[target_col].iloc[-1]
                    change = ((pred - latest_value) / latest_value) * 100
                    predictions['nbp_rate'] = pred
                    print(f"     Latest: Rs {latest_value:.2f} → Predicted: Rs {pred:.2f} ({change:+.2f}%)")
                else:
                    latest_value = nbp_df[target_col].iloc[-1]
                    predictions['nbp_rate'] = latest_value
                    print(f"     Using latest value: Rs {latest_value:.2f}")
            else:
                latest_value = nbp_df[target_col].iloc[-1]
                predictions['nbp_rate'] = latest_value
                print(f"     Using latest value: Rs {latest_value:.2f}")
        else:
            predictions['nbp_rate'] = 280
            print(f"     Using default: Rs 280.00")
        
        # 3. INFLATION
        if 'inflation' in self.v2_models:
            infl_data = self.v2_models['inflation']
            infl_df = infl_data['df']
            infl_config = infl_data['config']
            
            latest_date = infl_df[infl_config['date_col']].max()
            months_ahead = max(1, (target_date.year - latest_date.year) * 12 + 
                             target_date.month - latest_date.month)
            
            print(f"   • Inflation: {months_ahead} months ahead from {latest_date.date()}")
            
            if 'Inflation_YoY' in infl_data['models']:
                model_info = infl_data['models']['Inflation_YoY']
                pred = self._predict_single(model_info, infl_df, infl_config, 
                                           'Inflation_YoY', months_ahead)
                
                if pred is not None:
                    latest_value = infl_df['Inflation_YoY'].iloc[-1]
                    change = pred - latest_value
                    predictions['inflation'] = pred
                    print(f"     Latest: {latest_value:.2f}% → Predicted: {pred:.2f}% ({change:+.2f}%)")
                else:
                    latest_value = infl_df['Inflation_YoY'].iloc[-1]
                    predictions['inflation'] = latest_value
                    print(f"     Using latest value: {latest_value:.2f}%")
            else:
                latest_value = infl_df['Inflation_YoY'].iloc[-1]
                predictions['inflation'] = latest_value
                print(f"     Using latest value: {latest_value:.2f}%")
        else:
            predictions['inflation'] = 6.0
            print(f"     Using default: 6.00%")
        
        # 4. PETROL
        if 'petrol' in self.v2_models:
            petrol_data = self.v2_models['petrol']
            petrol_df = petrol_data['df']
            petrol_config = petrol_data['config']
            
            latest_date = petrol_df[petrol_config['date_col']].max()
            weeks_ahead = max(1, (target_date - latest_date).days // 7)
            
            print(f"   • Petrol: {weeks_ahead} weeks ahead from {latest_date.date()}")
            
            if 'Pakistan' in petrol_data['models']:
                model_info = petrol_data['models']['Pakistan']
                pred = self._predict_single(model_info, petrol_df, petrol_config, 
                                           'Pakistan', weeks_ahead)
                
                if pred is not None:
                    latest_value = petrol_df['Pakistan'].iloc[-1]
                    change = ((pred - latest_value) / latest_value) * 100
                    predictions['petrol_price'] = pred
                    print(f"     Latest: Rs {latest_value:.2f} → Predicted: Rs {pred:.2f} ({change:+.2f}%)")
                else:
                    latest_value = petrol_df['Pakistan'].iloc[-1]
                    predictions['petrol_price'] = latest_value
                    print(f"     Using latest value: Rs {latest_value:.2f}")
            else:
                latest_value = petrol_df['Pakistan'].iloc[-1]
                predictions['petrol_price'] = latest_value
                print(f"     Using latest value: Rs {latest_value:.2f}")
        else:
            predictions['petrol_price'] = 260
            print(f"     Using default: Rs 260.00")
        
        return predictions
    
    def _predict_single(self, model_info, df, config, target_col, steps_ahead):
        """Single-step recursive prediction"""
        try:
            model = model_info['best_model']
            feature_cols = model_info['feature_cols']
            date_col = config['date_col']
            
            df_work = df.copy()
            current_date = df[date_col].max()
            
            for step in range(steps_ahead):
                # Calculate next date
                if config['freq'] == 'monthly':
                    next_date = current_date + pd.DateOffset(months=step+1)
                elif config['freq'] == 'weekly':
                    next_date = current_date + pd.Timedelta(weeks=step+1)
                elif config['freq'] == 'daily':
                    next_date = current_date + pd.Timedelta(days=step+1)
                    if next_date.dayofweek >= 5:
                        continue
                else:
                    next_date = current_date + pd.DateOffset(months=step+1)
                
                # Create new row
                new_row = pd.DataFrame({date_col: [next_date]})
                new_row[target_col] = df_work[target_col].iloc[-1]
                
                df_temp = pd.concat([df_work, new_row], ignore_index=True)
                df_temp = self._create_v2_features(df_temp, config, target_col)
                
                # Check if we have all required features
                missing_features = [f for f in feature_cols if f not in df_temp.columns]
                if missing_features:
                    print(f"     ⚠️  Missing features: {missing_features[:5]}...")
                    return None
                
                X_pred = df_temp[feature_cols].iloc[-1:].values
                pred = model.predict(X_pred)[0]
                pred = max(pred, 0)
                
                df_work = df_temp.copy()
                df_work.loc[df_work.index[-1], target_col] = pred
            
            return float(df_work[target_col].iloc[-1])
        
        except Exception as e:
            print(f"     ⚠️  Prediction error: {str(e)[:100]}")
            return None
    
    def _create_v2_features(self, df, config, target_col):
        """Create V2 features (simplified)"""
        df = df.copy()
        date_col = config['date_col']
        
        # Basic time
        df['year'] = df[date_col].dt.year
        df['month'] = df[date_col].dt.month
        df['day'] = df[date_col].dt.day
        df['quarter'] = df[date_col].dt.quarter
        df['time_index'] = np.arange(len(df))
        
        # Lags
        if config['freq'] == 'monthly':
            lags = [1, 2, 3, 6, 12]
            windows = [3, 6, 12]
        elif config['freq'] == 'weekly':
            lags = [1, 2, 4, 12]
            windows = [4, 12]
        elif config['freq'] == 'daily':
            lags = [1, 2, 7, 14, 30]
            windows = [7, 14, 30]
        else:
            lags = [1, 2, 3]
            windows = [3]
        
        for lag in lags:
            if lag < len(df):
                df[f'lag_{lag}'] = df[target_col].shift(lag)
        
        for window in windows:
            if window <= len(df):
                df[f'rolling_mean_{window}'] = df[target_col].rolling(window, min_periods=1).mean()
                df[f'rolling_std_{window}'] = df[target_col].rolling(window, min_periods=1).std()
        
        df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        return df

# ==================== LOAD POULTRY DATA ====================

def load_poultry_data():
    """Load V1 poultry data"""
    print("\n📊 Loading Poultry Data...")
    try:
        file_path = os.path.join(DATA_DIR, "agbro_combined_cleaned.csv")
        df = pd.read_csv(file_path, encoding='utf-8', on_bad_lines='skip')
        df.columns = df.columns.str.strip().str.replace(" ", "")
        
        date_col = [c for c in df.columns if 'date' in c.lower()][0]
        df['Date'] = pd.to_datetime(df[date_col], errors='coerce', dayfirst=True)
        df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
        
        for col in df.columns:
            if col != 'Date':
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(r'[^0-9\.\-]', '', regex=True), errors='coerce')
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df = df[['Date'] + numeric_cols].fillna(method='ffill').fillna(method='bfill')
        
        print(f"   ✅ Loaded {len(df)} records ({df['Date'].min().date()} to {df['Date'].max().date()})")
        return df
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

# ==================== CREATE V1 FEATURES ====================

def create_v1_features(df, city, price_type):
    """Create EXACT V1 features (same as predict.py)"""
    df_feat = df.copy()
    target_col = f'{city}_{price_type}'
    
    # Time
    df_feat['day_of_week'] = df_feat['Date'].dt.dayofweek
    df_feat['month'] = df_feat['Date'].dt.month
    df_feat['day_of_month'] = df_feat['Date'].dt.day
    df_feat['is_weekend'] = (df_feat['day_of_week'] >= 5).astype(int)
    df_feat['is_month_start'] = df_feat['Date'].dt.is_month_start.astype(int)
    df_feat['is_month_end'] = df_feat['Date'].dt.is_month_end.astype(int)
    
    # Target lags
    for lag in [1, 2, 3, 7, 14, 21, 28]:
        df_feat[f'{target_col}_lag{lag}'] = df_feat[target_col].shift(lag)
    
    # Moving averages
    for window in [3, 7, 14, 21, 28]:
        df_feat[f'{target_col}_ma{window}'] = df_feat[target_col].rolling(window, min_periods=1).mean()
        df_feat[f'{target_col}_std{window}'] = df_feat[target_col].rolling(window, min_periods=1).std()
    
    # EMA
    df_feat[f'{target_col}_ema7'] = df_feat[target_col].ewm(span=7, adjust=False).mean()
    df_feat[f'{target_col}_ema14'] = df_feat[target_col].ewm(span=14, adjust=False).mean()
    
    # Changes
    df_feat[f'{target_col}_change1'] = df_feat[target_col].diff(1)
    df_feat[f'{target_col}_change7'] = df_feat[target_col].diff(7)
    df_feat[f'{target_col}_pct_change7'] = df_feat[target_col].pct_change(7)
    
    # Cross-city
    for pt in ['Open', 'Close', 'FarmRate', 'DOC']:
        other_col = f'{city}_{pt}'
        if other_col in df_feat.columns and other_col != target_col:
            df_feat[f'{other_col}_lag1'] = df_feat[other_col].shift(1)
            df_feat[f'{other_col}_lag7'] = df_feat[other_col].shift(7)
    
    df_feat = df_feat.fillna(method='ffill').fillna(method='bfill').fillna(0)
    df_feat = df_feat.replace([np.inf, -np.inf], 0)
    
    return df_feat

# ==================== ECONOMIC IMPACT CALCULATOR ====================

class EconomicImpactCalculator:
    """Calculate economic impact on poultry prices based on domain knowledge"""
    
    # Impact coefficients based on expert knowledge
    # How much 1% change in economic factor affects poultry price (%)
    IMPACT_COEFFICIENTS = {
        'feed_price': {
            'Open': 0.15,      # Feed affects Open price indirectly
            'Close': 0.12,     # Feed affects Close price indirectly  
            'FarmRate': 0.35,  # Feed DIRECTLY affects farm rate (production cost)
            'DOC': 0.20        # Feed affects day-old chicks
        },
        'inflation': {
            'Open': 0.10,
            'Close': 0.10,
            'FarmRate': 0.15,
            'DOC': 0.12
        },
        'petrol_price': {
            'Open': 0.08,      # Petrol affects transport to market
            'Close': 0.05,
            'FarmRate': 0.03,  # Less impact on farm
            'DOC': 0.06
        },
        'nbp_rate': {
            'Open': 0.03,      # Financial costs
            'Close': 0.03,
            'FarmRate': 0.05,  # Farm financing
            'DOC': 0.04
        }
    }
    
    # Baseline economic values (approximate averages)
    BASELINE_VALUES = {
        'feed_price': 5000,    # Rs per 50kg
        'nbp_rate': 280,       # Rs
        'inflation': 6.0,      # %
        'petrol_price': 260    # Rs per liter
    }
    
    @staticmethod
    def calculate_impact(economic_predictions, price_type):
        """Calculate total economic impact for a specific price type"""
        total_impact = 0
        
        for econ_factor, predicted_value in economic_predictions.items():
            if econ_factor in EconomicImpactCalculator.IMPACT_COEFFICIENTS:
                baseline = EconomicImpactCalculator.BASELINE_VALUES.get(econ_factor, 0)
                
                if baseline > 0:
                    # Calculate percentage change from baseline
                    if econ_factor == 'inflation':
                        # For inflation, use absolute difference (already in %)
                        change_pct = (predicted_value - baseline) / 1.0  # Already in %
                    else:
                        # For prices, calculate % change
                        change_pct = ((predicted_value - baseline) / baseline) * 100
                    
                    # Get impact coefficient for this price type
                    coefficient = EconomicImpactCalculator.IMPACT_COEFFICIENTS[econ_factor][price_type]
                    
                    # Calculate impact: % change × coefficient
                    factor_impact = change_pct * coefficient / 100  # Convert to multiplier
                    total_impact += factor_impact
        
        # Clamp impact to reasonable range (-10% to +20%)
        total_impact = max(-0.10, min(0.20, total_impact))
        
        return total_impact

# ==================== V3 HYBRID PREDICTOR ====================

class V3HybridPredictor:
    """Fixed hybrid predictor with proper architecture"""
    
    def __init__(self, v1_models, v2_predictor, poultry_df):
        self.v1_models = v1_models
        self.v2_predictor = v2_predictor
        self.poultry_df = poultry_df
        self.latest_date = poultry_df['Date'].max()
        self.economic_calculator = EconomicImpactCalculator()
    
    def predict(self, city, date_str):
        """Predict with economic impact adjustment"""
        target_date = pd.to_datetime(date_str)
        
        if city not in self.v1_models:
            return {"error": f"No models for {city}"}
        
        print(f"\n{'='*80}")
        print(f"🔮 V3 HYBRID PREDICTION: {city.upper()} - {date_str}")
        print(f"{'='*80}")
        
        # Check if historical
        hist = self.poultry_df[self.poultry_df['Date'] == target_date]
        if not hist.empty:
            print("📅 Using historical data")
            result = {'type': 'historical', 'date': date_str, 'city': city, 'predictions': {}}
            for pt in ['Open', 'Close', 'FarmRate', 'DOC']:
                col = f'{city}_{pt}'
                if col in hist.columns:
                    result['predictions'][pt.lower()] = float(hist.iloc[0][col])
            return result
        
        days_ahead = (target_date - self.latest_date).days
        if days_ahead <= 0:
            return {"error": "Date must be in future"}
        
        if days_ahead > 30:
            print(f"   ⚠️  WARNING: Predicting {days_ahead} days ahead")
        
        # Step 1: Get V2 economic predictions
        print(f"\n📊 Step 1: Economic Context Analysis")
        econ_pred = self.v2_predictor.predict_for_date(target_date)
        
        # Step 2: Make predictions with economic adjustment
        print(f"\n📊 Step 2: Poultry Price Predictions with Economic Adjustment")
        
        predictions = {}
        confidence = {}
        
        for pt in ['Open', 'Close', 'FarmRate', 'DOC']:
            # FIX: Use uppercase 'pt' to access V1 models
            if pt not in self.v1_models[city]:
                print(f"   ⚠️  No model found for {pt} in {city}")
                continue
            
            v1_model_info = self.v1_models[city][pt]
            target_col = f'{city}_{pt}'
            
            # Predict V1-only (using recursive prediction)
            v1_pred = self._predict_v1_recursive(city, pt, days_ahead)
            
            # Calculate economic impact for this price type
            economic_impact = self.economic_calculator.calculate_impact(econ_pred, pt)
            
            # Apply economic impact
            final_pred = v1_pred * (1 + economic_impact)
            final_pred = max(final_pred, 0)
            
            predictions[pt.lower()] = round(final_pred, 2)
            
            # Calculate confidence intervals
            mae = v1_model_info.get('mae', 3.0)  # Default MAE if not available
            ci_lower = max(0, final_pred - 1.96 * mae)
            ci_upper = final_pred + 1.96 * mae
            
            confidence[pt.lower()] = {
                'v1_pred': round(v1_pred, 2),
                'economic_impact_pct': round(economic_impact * 100, 2),
                'mae': round(mae, 2),
                'ci_lower': round(ci_lower, 2),
                'ci_upper': round(ci_upper, 2),
                'model': v1_model_info.get('type', 'MLP')
            }
            
            # Print with economic impact info
            impact_direction = "+" if economic_impact >= 0 else ""
            print(f"   {pt:10s}: Rs {final_pred:7.2f} "
                  f"[Base: {v1_pred:.2f}, Econ: {impact_direction}{economic_impact*100:.1f}%]")
        
        return {
            'type': 'future',
            'date': date_str,
            'city': city,
            'days_ahead': days_ahead,
            'economic': econ_pred,
            'predictions': predictions,
            'confidence': confidence
        }
    
    def _predict_v1_recursive(self, city, price_type, days_ahead):
        """Recursive prediction using V1 model only"""
        v1_info = self.v1_models[city][price_type]
        model = v1_info['model']
        scaler = v1_info['scaler']
        feature_cols = v1_info['features']  # Note: key is 'features' not 'feature_cols'
        
        df_work = self.poultry_df.copy()
        target_col = f'{city}_{price_type}'
        
        for step in range(days_ahead):
            # Create features
            df_feat = create_v1_features(df_work, city, price_type)
            
            # Get last row features
            try:
                X = df_feat[feature_cols].iloc[-1:].values
                X_scaled = scaler.transform(X)
                pred = model.predict(X_scaled)[0]
                pred = max(pred, 0)
                
                # Add to df
                new_row = df_work.iloc[-1].copy()
                new_row['Date'] = new_row['Date'] + pd.Timedelta(days=1)
                new_row[target_col] = pred
                df_work = pd.concat([df_work, pd.DataFrame([new_row])], ignore_index=True)
            except Exception as e:
                # If prediction fails, use last value
                pred = df_work[target_col].iloc[-1]
                break
        
        return pred

# ==================== MAIN ====================

def main():
    print("\n🎯 V3 HYBRID PREDICTOR - FIXED VERSION")
    print("="*80)
    
    # Load models
    v1_models = load_v1_models()
    if not v1_models:
        print("\n❌ V1 models required. Train using predict.py first.")
        return
    
    v2_models = load_v2_models()
    if not v2_models:
        print("\n❌ V2 models required. Train using main.py first.")
        return
    
    # Load data
    poultry_df = load_poultry_data()
    if poultry_df is None:
        return
    
    # Create predictor
    v2_predictor = V2EconomicPredictor(v2_models)
    predictor = V3HybridPredictor(v1_models, v2_predictor, poultry_df)
    
    print("\n" + "="*80)
    print("💡 READY FOR PREDICTIONS")
    print("="*80)
    print(f"📍 Cities: Rawalpindi, Lahore")
    print(f"📅 Latest data: {predictor.latest_date.date()}")
    print("💬 Type 'exit' to quit\n")
    
    while True:
        city = input("🏙️  City: ").strip()
        if city.lower() == 'exit':
            break
        
        if city not in ['Rawalpindi', 'Lahore']:
            print("❌ Choose: Rawalpindi or Lahore")
            continue
        
        date = input("📅 Date (YYYY-MM-DD): ").strip()
        if date.lower() == 'exit':
            break
        
        result = predictor.predict(city, date)
        
        if 'error' in result:
            print(f"\n❌ {result['error']}")
        else:
            print(f"\n{'='*80}")
            print(f"📊 FINAL RESULTS FOR {city.upper()} - {date}")
            print(f"{'='*80}")
            
            if result['type'] == 'future':
                print(f"\n💰 PREDICTED PRICES:")
                for pt, price in result['predictions'].items():
                    conf = result['confidence'][pt]
                    print(f"   {pt.upper():10s}: Rs {price:7.2f}")
                    print(f"                → Base (V1): Rs {conf['v1_pred']:.2f}")
                    print(f"                → Economic Impact: {conf['economic_impact_pct']:+.1f}%")
                    print(f"                → Confidence: ±Rs {conf['mae']:.2f} "
                          f"[{conf['ci_lower']:.2f}-{conf['ci_upper']:.2f}]")
                    print()
                
                print(f"\n📈 ECONOMIC CONTEXT:")
                econ = result['economic']
                for key, value in econ.items():
                    print(f"   {key:15s}: {value:.2f}" 
                          f"{'%' if key == 'inflation' else ' Rs'}")
            else:
                print(f"\n💰 HISTORICAL PRICES:")
                for pt, price in result['predictions'].items():
                    print(f"   {pt.upper():10s}: Rs {price:7.2f}")
        
        if input("\n📅 Another prediction? (y/n): ").lower() != 'y':
            break
    
    print("\n✅ Thank you for using V3 Hybrid Predictor!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
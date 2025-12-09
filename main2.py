# ======================================================================
# 🎯 V3 ENSEMBLE — TRUE V1 MODELS + ECONOMIC DELTA + V2 FORECAST INPUTS
# ======================================================================

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

print("="*80)
print("🎯 V3 ENSEMBLE — TRUE V1 + ECONOMIC DELTA + V2 FORECASTING")
print("="*80)

DATA_DIR = "data"
V1_MODEL_DIR = "models_selected"
V2_MODEL_DIR = "models"
V3_MODEL_DIR = "v3_ensemble_delta"
os.makedirs(V3_MODEL_DIR, exist_ok=True)

# ======================================================================
# 📦 LOAD V1 MODELS (YOUR EXCELLENT TRAINED MODELS)
# ======================================================================

def load_v1_models():
    print("\n📦 Loading V1 Models...")
    
    v1_file = os.path.join(V1_MODEL_DIR, "lahore_rawalpindi_models.joblib")
    if not os.path.exists(v1_file):
        print("❌ Missing V1 model file:", v1_file)
        return None

    try:
        raw = joblib.load(v1_file)
        final = {}

        for city in ["Rawalpindi", "Lahore"]:
            if city not in raw: 
                continue

            final[city] = {}
            for pt in ["Open", "Close", "FarmRate", "DOC"]:
                if pt in raw[city]:
                    info = raw[city][pt]
                    # normalize keys
                    final[city][pt.lower()] = {
                        "model": info.get("model"),
                        "scaler": info.get("scaler"),
                        "features": info.get("features"),
                        "mae": info.get("mae", 0),
                        "r2": info.get("r2", 0)
                    }

        print("   ✅ Loaded V1 Models:")
        for city in final:
            print(f"      • {city}: {list(final[city].keys())}")

        return final

    except Exception as e:
        print("❌ Error loading V1:", e)
        return None

# ======================================================================
# 📦 LOAD V2 ECONOMIC MODELS
# ======================================================================

def load_v2_models():
    print("\n📦 Loading V2 Economic Models...")

    v2_file = os.path.join(V2_MODEL_DIR, "economic_models_v14.joblib")
    if not os.path.exists(v2_file):
        print("❌ Missing V2 model file:", v2_file)
        return None

    try:
        v2 = joblib.load(v2_file)
        print("   ✅ V2 Models Loaded")
        for k in v2:
            print(f"      • {k.upper()}")
        return v2
    except Exception as e:
        print("❌ Error loading V2:", e)
        return None

# ======================================================================
# 🐔 LOAD POULTRY DATA
# ======================================================================

def load_poultry_data():
    print("\n📊 Loading Poultry Dataset...")
    try:
        fp = os.path.join(DATA_DIR, "agbro_combined_cleaned.csv")
        df = pd.read_csv(fp, encoding="utf-8", on_bad_lines="skip")
        df.columns = df.columns.str.strip().str.replace(" ", "")

        date_col = [c for c in df.columns if "date" in c.lower()][0]
        df["Date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

        for c in df.columns:
            if c != "Date":
                df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[^0-9\.\-]", "", regex=True), errors="coerce")

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df = df[["Date"] + num_cols].fillna(method="ffill").fillna(method="bfill")

        print(f"   ✅ Loaded {len(df)} rows from {df['Date'].min().date()} to {df['Date'].max().date()}")
        return df

    except Exception as e:
        print("❌ Failed to load poultry data:", e)
        return None

# ======================================================================
# 🔮 FORECAST ECONOMIC VARIABLES USING V2 MODELS
# ======================================================================

def forecast_econ(v2_models, days_ahead):
    """
    Forecast feed, nbp, inflation, petrol for days_ahead using V2 models.
    If V2 is not predictive, fallback to last known value.
    """

    fallback = {"feed": 5234.0, "nbp": 280.65, "inflation": 6.1, "petrol": 267.15}
    out = {}

    # helper safe getter
    def safe_last(df, col, default):
        try:
            return float(df[col].iloc[-1])
        except:
            return default

    # ---------------- FEED ----------------
    try:
        feed_df = v2_models["feed"]["df"]
        out["feed_price"] = safe_last(feed_df, "price_50kg_rs", fallback["feed"])
    except:
        out["feed_price"] = fallback["feed"]

    # ---------------- NBP ----------------
    try:
        df = v2_models["nbp"]["df"]
        rate_col = [c for c in df.columns if "rate" in c.lower()][0]
        out["nbp_rate"] = safe_last(df, rate_col, fallback["nbp"])
    except:
        out["nbp_rate"] = fallback["nbp"]

    # ---------------- INFLATION ----------------
    try:
        df = v2_models["inflation"]["df"]
        out["inflation"] = safe_last(df, "Inflation_YoY", fallback["inflation"])
    except:
        out["inflation"] = fallback["inflation"]

    # ---------------- PETROL ----------------
    try:
        df = v2_models["petrol"]["df"]
        out["petrol_price"] = safe_last(df, "Pakistan", fallback["petrol"])
    except:
        out["petrol_price"] = fallback["petrol"]

    # NOTE:
    # If your V2 supports true forecasting,
    # you can replace these "last-value" predictions with recursive multi-step.

    return out

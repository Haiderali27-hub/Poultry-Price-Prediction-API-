# ======================================================================
# 🎯 V3 ENSEMBLE — TRUE V1 MODELS + ECONOMIC DELTA + V2 FORECAST INPUTS
# ======================================================================
# Full patched version: uses saved V1 models for baseline, trains delta on
# V1 residuals using economic features, forecasts econ inputs for target
# date (last-value fallback), and outputs human-friendly predictions.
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
# ---------------------------- HELPERS ---------------------------------
# ======================================================================

def safe_last(df, col, default=np.nan):
    try:
        return float(df[col].iloc[-1])
    except Exception:
        return default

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
                    final[city][pt.lower()] = {
                        "model": info.get("model"),
                        "scaler": info.get("scaler"),
                        "features": info.get("features"),  # ordered list expected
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
        print("   ✅ V2 Models Loaded:", ", ".join([k.upper() for k in v2.keys()]))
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
# 🔗 MERGE ECONOMIC FEATURES (historical)
# ======================================================================

def merge_economic_features(poultry_df, econ_data):
    print("\n🔗 Merging Economic Features...")
    df = poultry_df.copy()
    for econ_type, econ_df in econ_data.items():
        df = pd.merge_asof(
            df.sort_values("Date"),
            econ_df.sort_values("Date"),
            on="Date",
            direction="backward"
        )
    # forward/backward fill common econ cols
    for col in ["feed_price", "nbp_rate", "inflation", "petrol_price"]:
        if col in df.columns:
            df[col] = df[col].fillna(method="ffill").fillna(method="bfill")
    print(f"   ✅ Merged: {len(df)} records with economic features")
    return df

# ======================================================================
# 🔮 FORECAST ECONOMIC VARIABLES USING V2 MODELS (for prediction)
# ======================================================================

def forecast_econ(v2_models, days_ahead):
    """
    Forecast feed, nbp, inflation, petrol for days_ahead using V2 models.
    If V2 does not support multi-step forecasting, fall back to last-known value.
    """
    fallback = {"feed": 5234.0, "nbp": 280.65, "inflation": 6.1, "petrol": 267.15}
    out = {}
    # FEED
    try:
        if "feed" in v2_models and "model" in v2_models["feed"]:
            # If V2 feed model supports multi-step, implement here
            # For now: use last known from v2 df (fallback to fallback value)
            df = v2_models["feed"].get("df")
            out["feed_price"] = safe_last(df, "price_50kg_rs", fallback["feed"])
        else:
            df = v2_models.get("feed", {}).get("df")
            out["feed_price"] = safe_last(df, "price_50kg_rs", fallback["feed"])
    except Exception:
        out["feed_price"] = fallback["feed"]
    # NBP
    try:
        if "nbp" in v2_models:
            df = v2_models["nbp"].get("df")
            if df is not None:
                rate_col = [c for c in df.columns if "rate" in c.lower()][0]
                out["nbp_rate"] = safe_last(df, rate_col, fallback["nbp"])
            else:
                out["nbp_rate"] = fallback["nbp"]
        else:
            out["nbp_rate"] = fallback["nbp"]
    except Exception:
        out["nbp_rate"] = fallback["nbp"]
    # INFLATION
    try:
        if "inflation" in v2_models:
            df = v2_models["inflation"].get("df")
            out["inflation"] = safe_last(df, "Inflation_YoY", fallback["inflation"])
        else:
            out["inflation"] = fallback["inflation"]
    except Exception:
        out["inflation"] = fallback["inflation"]
    # PETROL
    try:
        if "petrol" in v2_models:
            df = v2_models["petrol"].get("df")
            out["petrol_price"] = safe_last(df, "Pakistan", fallback["petrol"])
        else:
            out["petrol_price"] = fallback["petrol"]
    except Exception:
        out["petrol_price"] = fallback["petrol"]
    # NOTE: replace last-value behavior above with proper multi-step forecasts if your v2 models expose a forecast/predict method.
    return out

# ======================================================================
# ==================== V1 PREDICTIONS FOR TRAINING =======================
# ======================================================================

def generate_v1_predictions(df, v1_models, city, price_type):
    """
    Produce V1 baseline predictions using the saved V1 model when available.
    Non-recursive: uses each row's feature vector to predict using saved model.
    Falls back to shift(1) if model/scaler/features are missing or fail.
    Returns dataframe with v1_pred, actual, residual columns.
    """
    # determine price column
    if price_type.lower() == "doc":
        price_col = f"{city}_DOC" if f"{city}_DOC" in df.columns else (f"{city}_Doc" if f"{city}_Doc" in df.columns else None)
    elif price_type.lower() == "farmrate":
        price_col = f"{city}_FarmRate" if f"{city}_FarmRate" in df.columns else None
    else:
        price_col = f"{city}_{price_type.capitalize()}" if f"{city}_{price_type.capitalize()}" in df.columns else None

    if price_col is None or price_col not in df.columns:
        return None

    df_work = df.copy().reset_index(drop=True)
    # default fallback: lag-1
    try:
        v1_info = v1_models[city][price_type.lower()]
        model = v1_info.get("model")
        scaler = v1_info.get("scaler")
        feature_cols = v1_info.get("features")
        if model is None or scaler is None or not feature_cols:
            raise KeyError("Missing parts of V1 model; fallback to lag proxy.")
        # Build feature matrix using the ordered feature list. If columns missing, fill with zeros.
        X = df_work.reindex(columns=feature_cols, fill_value=0).values
        # Ensure shape matches scaler expectation
        if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != X.shape[1]:
            # mismatch; fallback
            raise ValueError("Scaler feature size mismatch; fallback to lag proxy.")
        X_scaled = scaler.transform(X)
        preds = model.predict(X_scaled)
        df_work["v1_pred"] = preds
    except Exception as e:
        # fallback
        df_work["v1_pred"] = df_work[price_col].shift(1)

    df_work["actual"] = df_work[price_col]
    df_work["residual"] = df_work["actual"] - df_work["v1_pred"]
    df_train = df_work.dropna(subset=["v1_pred", "actual", "residual"]).copy()
    return df_train

# ======================================================================
# ======================= TRAIN DELTA MODELS ============================
# ======================================================================

def train_delta_models(df_with_econ, v1_models, cities, price_types):
    """
    Train economic delta models to predict residual = actual - v1_pred.
    Stores per-city per-target: model, scaler, features, delta_mae, v1_test_mae, final_test_mae, improvement_pct
    """
    print("\n🎯 Training Economic Delta Models...")
    delta_models = {}

    for city in cities:
        if city not in v1_models:
            continue
        delta_models[city] = {}
        print(f"\n📍 {city}")

        for price_type in price_types:
            pt_key = price_type.lower()
            if pt_key not in v1_models[city]:
                continue
            print(f"   🔹 {price_type.upper()}...")

            df_train_all = generate_v1_predictions(df_with_econ, v1_models, city, price_type)
            if df_train_all is None or len(df_train_all) < 120:
                print("      ⚠️  Insufficient data for training delta (need ~120 rows).")
                continue

            df_train = df_train_all.copy()

            # Build economic features list and engineered columns
            econ_features = []
            if "feed_price" in df_train.columns:
                df_train["feed_change"] = df_train["feed_price"].diff(1).fillna(0)
                df_train["feed_change_pct"] = df_train["feed_price"].pct_change(1).fillna(0)
                econ_features += ["feed_price", "feed_change", "feed_change_pct"]
            if "nbp_rate" in df_train.columns:
                df_train["nbp_change"] = df_train["nbp_rate"].diff(1).fillna(0)
                df_train["nbp_change_pct"] = df_train["nbp_rate"].pct_change(1).fillna(0)
                econ_features += ["nbp_rate", "nbp_change", "nbp_change_pct"]
            if "inflation" in df_train.columns:
                econ_features += ["inflation"]
            if "petrol_price" in df_train.columns:
                df_train["petrol_change"] = df_train["petrol_price"].diff(1).fillna(0)
                econ_features += ["petrol_price", "petrol_change"]
            # interactions
            if "feed_price" in df_train.columns and "v1_pred" in df_train.columns:
                df_train["feed_to_price_ratio"] = df_train["feed_price"] / (df_train["v1_pred"] + 1e-9)
                econ_features += ["feed_to_price_ratio"]
            if "nbp_rate" in df_train.columns and "feed_price" in df_train.columns:
                df_train["feed_usd"] = df_train["feed_price"] / (df_train["nbp_rate"] + 1e-9)
                econ_features += ["feed_usd"]

            # Ensure we have at least one econ feature
            if len(econ_features) == 0:
                print("      ⚠️  No economic features present, skipping delta training.")
                continue

            # prepare X,y
            df_train = df_train.fillna(0).replace([np.inf, -np.inf], 0)
            split_idx = int(len(df_train) * 0.8)
            X = df_train[econ_features].values
            y_residual = df_train["residual"].values  # residual = actual - v1_pred

            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y_residual[:split_idx], y_residual[split_idx:]

            # scale
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # train model
            model = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
            model.fit(X_train_scaled, y_train)

            # eval on test
            delta_pred_on_test = model.predict(X_test_scaled)
            delta_mae = mean_absolute_error(y_test, delta_pred_on_test)

            # v1 baseline predictions on test set (reconstruct from df_train)
            v1_pred_test = df_train["v1_pred"].iloc[split_idx:].values
            y_test_actual = df_train["actual"].iloc[split_idx:].values

            # final combined predictions and metrics
            final_pred_test = v1_pred_test + delta_pred_on_test
            final_mae = mean_absolute_error(y_test_actual, final_pred_test)
            v1_baseline_mae_on_test = mean_absolute_error(y_test_actual, v1_pred_test)

            improvement_pct = (v1_baseline_mae_on_test - final_mae) / (v1_baseline_mae_on_test + 1e-9) * 100.0

            # store model and metrics
            delta_models[city][pt_key] = {
                "model": model,
                "scaler": scaler,
                "features": econ_features,
                "delta_mae": float(delta_mae),
                "v1_test_mae": float(v1_baseline_mae_on_test),
                "final_test_mae": float(final_mae),
                "improvement_pct": float(improvement_pct),
                # for debugging/analysis
                "train_rows": len(df_train),
            }

            print(f"      ✅ V1 baseline MAE (test): {v1_baseline_mae_on_test:.3f}")
            print(f"      ✅ Delta MAE (residual on test): {delta_mae:.3f}")
            print(f"      ✅ Final combined MAE (test): {final_mae:.3f}  (improvement: {improvement_pct:.2f}%)")

    return delta_models

# ======================================================================
# ======================== ENSEMBLE PREDICTOR ===========================
# ======================================================================

class V3EnsemblePredictor:
    def __init__(self, v1_models, delta_models, v2_models, poultry_df):
        self.v1_models = v1_models
        self.delta_models = delta_models
        self.v2_models = v2_models
        self.poultry_df = poultry_df
        self.latest_date = poultry_df["Date"].max()

    # V1 baseline for prediction (attempt to use saved V1 model on last row)
    def _get_v1_baseline(self, city, price_type):
        """
        Try to predict using saved V1 model for the latest row.
        Fallback to last-known price if model unavailable or fails.
        """
        try:
            info = self.v1_models[city][price_type]
            model = info.get("model")
            scaler = info.get("scaler")
            feature_cols = info.get("features")
            if model is None or scaler is None or not feature_cols:
                raise KeyError("V1 model parts missing")
            # build feature row for last date
            last_row = self.poultry_df.reindex(columns=feature_cols, fill_value=0).iloc[-1:].values
            if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != last_row.shape[1]:
                raise ValueError("Scaler/feature length mismatch")
            Xs = scaler.transform(last_row)
            pred = model.predict(Xs)[0]
            return float(pred)
        except Exception:
            # fallback: last known actual price column
            if price_type == "doc":
                col = f"{city}_DOC" if f"{city}_DOC" in self.poultry_df.columns else (f"{city}_Doc" if f"{city}_Doc" in self.poultry_df.columns else None)
            elif price_type == "farmrate":
                col = f"{city}_FarmRate"
            else:
                col = f"{city}_{price_type.capitalize()}"
            try:
                return float(self.poultry_df[col].iloc[-1])
            except Exception:
                return 0.0

    def _get_economic_delta(self, city, price_type, econ_state):
        """
        Compute the delta using trained delta model and the econ_state dict.
        econ_state keys: feed_price, nbp_rate, inflation, petrol_price
        """
        try:
            delta_info = self.delta_models[city][price_type]
            model = delta_info["model"]
            scaler = delta_info["scaler"]
            features = delta_info["features"]
            # build feature vector in correct order
            feat_dict = {}
            latest = self.poultry_df.iloc[-1]
            # feed
            if "feed_price" in features:
                feat_dict["feed_price"] = econ_state.get("feed_price", latest.get("feed_price", 0))
            if "feed_change" in features:
                prev = latest.get("feed_price", econ_state.get("feed_price", 0))
                feat_dict["feed_change"] = econ_state.get("feed_price", prev) - prev
            if "feed_change_pct" in features:
                prev = latest.get("feed_price", econ_state.get("feed_price", 0))
                feat_dict["feed_change_pct"] = (econ_state.get("feed_price", prev) - prev) / (prev + 1e-9)
            # nbp
            if "nbp_rate" in features:
                feat_dict["nbp_rate"] = econ_state.get("nbp_rate", latest.get("nbp_rate", 0))
            if "nbp_change" in features:
                prev = latest.get("nbp_rate", econ_state.get("nbp_rate", 0))
                feat_dict["nbp_change"] = econ_state.get("nbp_rate", prev) - prev
            if "nbp_change_pct" in features:
                prev = latest.get("nbp_rate", econ_state.get("nbp_rate", 0))
                feat_dict["nbp_change_pct"] = (econ_state.get("nbp_rate", prev) - prev) / (prev + 1e-9)
            # inflation
            if "inflation" in features:
                feat_dict["inflation"] = econ_state.get("inflation", latest.get("inflation", 0))
            # petrol
            if "petrol_price" in features:
                feat_dict["petrol_price"] = econ_state.get("petrol_price", latest.get("petrol_price", 0))
            if "petrol_change" in features:
                prev = latest.get("petrol_price", econ_state.get("petrol_price", 0))
                feat_dict["petrol_change"] = econ_state.get("petrol_price", prev) - prev
            # interactions
            if "feed_to_price_ratio" in features:
                v1_pred = self._get_v1_baseline(city, price_type)
                feat_dict["feed_to_price_ratio"] = econ_state.get("feed_price", latest.get("feed_price", 0)) / (v1_pred + 1e-9)
            if "feed_usd" in features:
                feat_dict["feed_usd"] = econ_state.get("feed_price", latest.get("feed_price", 0)) / (econ_state.get("nbp_rate", latest.get("nbp_rate", 1)) + 1e-9)

            # ensure order
            X = np.array([[feat_dict.get(f, 0.0) for f in features]])
            Xs = scaler.transform(X)
            delta = float(model.predict(Xs)[0])
            return delta
        except Exception:
            return 0.0

    def predict(self, city, date_str):
        """
        Predict for given city and date (YYYY-MM-DD).
        Returns a dict with predictions and meta info.
        """
        target_date = pd.to_datetime(date_str)
        days_ahead = (target_date - self.latest_date).days
        if days_ahead <= 0:
            return {"error": "Please provide a future date (after last data date: %s)" % (self.latest_date.date(),)}

        print("\n" + "="*80)
        print(f"🔮 V3 ENSEMBLE PREDICTION: {city.upper()} - {date_str}")
        print("="*80)
        print(f"📅 Predicting {days_ahead} days ahead (last data: {self.latest_date.date()})")

        # Forecast economic state for days_ahead
        econ_state = forecast_econ(self.v2_models, days_ahead)
        print("\n📊 Economic Context (forecast for target date):")
        print(f"   Feed: Rs {econ_state['feed_price']:.2f}")
        print(f"   NBP : Rs {econ_state['nbp_rate']:.2f}")
        print(f"   Inflation: {econ_state['inflation']:.2f}%")
        print(f"   Petrol: Rs {econ_state['petrol_price']:.2f}")

        predictions = {}

        print("\n📊 Predictions:")
        for pt in ["open", "close", "farmrate", "doc"]:
            if pt not in self.v1_models.get(city, {}):
                continue
            # V1 baseline
            v1_pred = float(self._get_v1_baseline(city, pt))
            v1_mae = float(self.v1_models[city][pt]["mae"])
            # delta
            if pt in self.delta_models.get(city, {}):
                delta = float(self._get_economic_delta(city, pt, econ_state))
                delta_info = self.delta_models[city][pt]
                final_test_mae = float(delta_info.get("final_test_mae", v1_mae))
                improvement_pct = float(delta_info.get("improvement_pct", 0.0))
            else:
                delta = 0.0
                final_test_mae = v1_mae
                improvement_pct = 0.0

            final_pred = max(v1_pred + delta, 0.0)
            econ_impact_pct = (delta / (v1_pred + 1e-9)) * 100.0 if v1_pred != 0 else 0.0

            ci_lower = final_pred - 1.96 * final_test_mae
            ci_upper = final_pred + 1.96 * final_test_mae

            predictions[pt] = {
                "final": round(final_pred, 2),
                "v1_baseline": round(v1_pred, 2),
                "economic_delta": round(delta, 2),
                "economic_impact_pct": round(econ_impact_pct, 2),
                "v1_mae": round(v1_mae, 3),
                "final_test_mae": round(final_test_mae, 3),
                "improvement_pct": round(improvement_pct, 2),
                "ci_lower": round(ci_lower, 2),
                "ci_upper": round(ci_upper, 2)
            }

            print(f"\n   {pt.upper():8s}: Rs {final_pred:8.2f}  ±{final_test_mae:.3f}")
            print(f"      ├─ V1 Baseline: {v1_pred:.2f} (original MAE: ±{v1_mae:.3f})")
            print(f"      ├─ Economic Δ:  {delta:+.2f} ({econ_impact_pct:+.2f}%)")
            print(f"      └─ 95% CI: [{ci_lower:.2f} - {ci_upper:.2f}]")

        return {
            "city": city,
            "date": date_str,
            "days_ahead": days_ahead,
            "economic": econ_state,
            "predictions": predictions
        }

# ======================================================================
# =========================== MAIN =====================================
# ======================================================================

def main():
    v1_models = load_v1_models()
    if not v1_models:
        print("\n❌ V1 models required — aborting.")
        return

    v2_models = load_v2_models()
    if not v2_models:
        print("\n⚠️ Warning: V2 models not found. We'll proceed with last-value econ fallback (less ideal).")
        v2_models = {}

    poultry_df = load_poultry_data()
    if poultry_df is None:
        return

    # Extract econ historical frames from v2_models (if present) to merge
    econ_data = {}
    try:
        if "feed" in v2_models and "df" in v2_models["feed"]:
            df_f = v2_models["feed"]["df"].copy()
            cfg = v2_models["feed"].get("config", {})
            # attempt date col
            date_col = cfg.get("date_col", df_f.columns[0])
            df_f["Date"] = pd.to_datetime(df_f[date_col], errors="coerce")
            if "price_50kg_rs" in df_f.columns:
                econ_data["feed"] = df_f[["Date", "price_50kg_rs"]].rename(columns={"price_50kg_rs": "feed_price"})
        if "nbp" in v2_models and "df" in v2_models["nbp"]:
            df_n = v2_models["nbp"]["df"].copy()
            cfg = v2_models["nbp"].get("config", {})
            date_col = cfg.get("date_col", df_n.columns[0])
            df_n["Date"] = pd.to_datetime(df_n[date_col], errors="coerce")
            rate_col = [c for c in df_n.columns if "rate" in c.lower()][0]
            econ_data["nbp"] = df_n[["Date", rate_col]].rename(columns={rate_col: "nbp_rate"})
        if "inflation" in v2_models and "df" in v2_models["inflation"]:
            df_i = v2_models["inflation"]["df"].copy()
            cfg = v2_models["inflation"].get("config", {})
            date_col = cfg.get("date_col", df_i.columns[0])
            df_i["Date"] = pd.to_datetime(df_i[date_col], errors="coerce")
            if "Inflation_YoY" in df_i.columns:
                econ_data["inflation"] = df_i[["Date", "Inflation_YoY"]].rename(columns={"Inflation_YoY": "inflation"})
        if "petrol" in v2_models and "df" in v2_models["petrol"]:
            df_p = v2_models["petrol"]["df"].copy()
            cfg = v2_models["petrol"].get("config", {})
            date_col = cfg.get("date_col", df_p.columns[0])
            df_p["Date"] = pd.to_datetime(df_p[date_col], errors="coerce")
            if "Pakistan" in df_p.columns:
                econ_data["petrol"] = df_p[["Date", "Pakistan"]].rename(columns={"Pakistan": "petrol_price"})
    except Exception as e:
        print("⚠️ Warning during extraction of econ historical frames:", e)

    if econ_data:
        df_with_econ = merge_economic_features(poultry_df, econ_data)
    else:
        # create dummy econ cols from last-known values if no econ history
        df_with_econ = poultry_df.copy()
        last = df_with_econ.iloc[-1]
        df_with_econ["feed_price"] = df_with_econ.get("feed_price", last.get("feed_price", 5234.0))
        df_with_econ["nbp_rate"] = df_with_econ.get("nbp_rate", last.get("nbp_rate", 280.65))
        df_with_econ["inflation"] = df_with_econ.get("inflation", last.get("inflation", 6.1))
        df_with_econ["petrol_price"] = df_with_econ.get("petrol_price", last.get("petrol_price", 267.15))
        print("⚠️ No econ history available; using constant last-known econ columns.")

    # Train delta models
    cities = ["Rawalpindi", "Lahore"]
    price_types = ["Open", "Close", "FarmRate", "DOC"]

    delta_models = train_delta_models(df_with_econ, v1_models, cities, price_types)

    # Save v3 complete
    out_path = os.path.join(V3_MODEL_DIR, "v3_ensemble_complete.joblib")
    joblib.dump({
        "v1_models": v1_models,
        "delta_models": delta_models,
        "v2_models": v2_models,
        "poultry_df": df_with_econ
    }, out_path)
    print(f"\n💾 Saved V3 ensemble to: {out_path}")

    # Run CLI predictor
    predictor = V3EnsemblePredictor(v1_models, delta_models, v2_models, df_with_econ)
    print("\n" + "="*80)
    print("💡 READY FOR PREDICTIONS")
    print("="*80)

    while True:
        try:
            city = input("\n🏙️  City (Rawalpindi/Lahore or 'exit'): ").strip()
            if city.lower() == "exit":
                break
            if city not in cities:
                print("Unknown city. Choose Rawalpindi or Lahore.")
                continue
            date = input("📅 Date (YYYY-MM-DD or 'exit'): ").strip()
            if date.lower() == "exit":
                break
            # validate date
            try:
                pd.to_datetime(date)
            except:
                print("Invalid date format. Use YYYY-MM-DD.")
                continue

            result = predictor.predict(city, date)
            if "error" in result:
                print("Error:", result["error"])
                continue
            # final print
            print("\n" + "="*80)
            print("📊 FINAL RESULTS")
            print("="*80)
            for pt, d in result["predictions"].items():
                print(f"\n{pt.upper():8s}: Rs {d['final']:.2f}")
                print(f"   V1 baseline: {d['v1_baseline']:.2f}  |  Δ: {d['economic_delta']:+.2f} ({d['economic_impact_pct']:+.2f}%)")
                print(f"   V1 MAE (orig): {d['v1_mae']:.3f}  |  Final MAE (test): {d['final_test_mae']:.3f}  |  Improvement: {d['improvement_pct']:+.2f}%")
                print(f"   95% CI: [{d['ci_lower']:.2f} - {d['ci_upper']:.2f}]")
            cont = input("\n📅 Another? (y/n): ").strip().lower()
            if cont != "y":
                break
        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as e:
            print("Unexpected error:", e)
            break

if __name__ == "__main__":
    main()

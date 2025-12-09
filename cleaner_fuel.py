"""
Quick diagnostic to check V1 model structure
"""
import joblib
import os

V1_MODEL_DIR = "models_selected"
v1_file = os.path.join(V1_MODEL_DIR, 'lahore_rawalpindi_models.joblib')

print("Loading V1 models from:", v1_file)
v1_data = joblib.load(v1_file)

print("\n" + "="*80)
print("V1 MODEL STRUCTURE ANALYSIS")
print("="*80)

print(f"\nTop-level type: {type(v1_data)}")
print(f"Top-level keys: {list(v1_data.keys()) if isinstance(v1_data, dict) else 'Not a dict'}")

for city_key in v1_data.keys():
    print(f"\n{'='*60}")
    print(f"CITY: {city_key}")
    print(f"{'='*60}")
    
    city_data = v1_data[city_key]
    print(f"Type: {type(city_data)}")
    
    if isinstance(city_data, dict):
        print(f"Keys: {list(city_data.keys())}")
        
        for price_key in city_data.keys():
            print(f"\n  {price_key}:")
            price_data = city_data[price_key]
            print(f"    Type: {type(price_data)}")
            
            if isinstance(price_data, dict):
                print(f"    Keys: {list(price_data.keys())}")
                
                # Check what's in each key
                for k, v in price_data.items():
                    print(f"      {k}: {type(v)}")
            else:
                print(f"    Value: {price_data}")

print("\n" + "="*80)
print("SAMPLE ACCESS TEST")
print("="*80)

# Try different access patterns
try:
    print("\n1. Trying: v1_data['Rawalpindi']['open']")
    sample = v1_data['Rawalpindi']['open']
    print(f"   SUCCESS: {type(sample)}")
    if isinstance(sample, dict):
        print(f"   Keys: {list(sample.keys())}")
except Exception as e:
    print(f"   FAILED: {e}")

try:
    print("\n2. Trying: v1_data['Rawalpindi']['Open']")
    sample = v1_data['Rawalpindi']['Open']
    print(f"   SUCCESS: {type(sample)}")
    if isinstance(sample, dict):
        print(f"   Keys: {list(sample.keys())}")
except Exception as e:
    print(f"   FAILED: {e}")

try:
    print("\n3. Trying to find 'model' key")
    for city in ['Rawalpindi', 'Lahore']:
        if city in v1_data:
            for pt_key in v1_data[city].keys():
                price_data = v1_data[city][pt_key]
                if isinstance(price_data, dict) and 'model' in price_data:
                    print(f"   Found model in: {city}/{pt_key}")
                    print(f"   Model type: {type(price_data['model'])}")
                    print(f"   Has scaler: {'scaler' in price_data}")
                    print(f"   Has features: {'feature_cols' in price_data or 'features' in price_data}")
                    break
            break
except Exception as e:
    print(f"   FAILED: {e}")
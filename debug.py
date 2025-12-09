import joblib

# Load the saved V1 models
m = joblib.load("models_selected/lahore_rawalpindi_models.joblib")

# Print top-level keys
print("=== Top-Level Keys ===")
print(m.keys())

# Print Rawalpindi keys
print("\n=== Rawalpindi Keys ===")
print(m['Rawalpindi'].keys())

# Print feature lists for all targets
for target in m['Rawalpindi'].keys():
    print(f"\n--- {target.upper()} FEATURES ---")
    print(m['Rawalpindi'][target]['features'])

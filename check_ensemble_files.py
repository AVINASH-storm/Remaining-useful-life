# Check ensemble files
import os
import json

print("=== Checking Ensemble Files ===")
ensemble_dir = "models/ensemble/ensemble_FD001"

# Check config
config_path = os.path.join(ensemble_dir, "ensemble_config.json")
if os.path.exists(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    print(f"Config: {config}")
else:
    print("Config file missing")

# Check model files
files = os.listdir(ensemble_dir)
print(f"Files: {files}")

# Check if the ensemble class has the predict method by reading the file directly
print("\n=== Checking Ensemble Class Definition ===")
ensemble_file = "models/ensemble/ensemble.py"
with open(ensemble_file, 'r') as f:
    content = f.read()
    if "def predict(" in content:
        print("+ predict method found in class definition")
    else:
        print("- predict method NOT found in class definition")

print("\n=== Analysis Complete ===")
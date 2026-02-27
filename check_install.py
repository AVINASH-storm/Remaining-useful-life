import sys
import platform

print("🔍 Predictive Maintenance - Installation Check")
print("=" * 50)

# Python version
print(f"Python Version: {sys.version}")
print(f"Platform: {platform.system()} {platform.release()}")

# Check core packages
packages = [
    ('fastapi', 'FastAPI'),
    ('uvicorn', 'Uvicorn'),
    ('streamlit', 'Streamlit'),
    ('pandas', 'Pandas'),
    ('numpy', 'NumPy'),
    ('sklearn', 'Scikit-learn'),
    ('plotly', 'Plotly'),
    ('requests', 'Requests')
]

print("\n📦 Package Status:")
all_good = True

for package, name in packages:
    try:
        __import__(package)
        print(f"✅ {name}: Installed")
    except ImportError:
        print(f"❌ {name}: Missing")
        all_good = False

# Optional packages
optional = [
    ('tensorflow', 'TensorFlow'),
    ('mlflow', 'MLflow'),
    ('optuna', 'Optuna')
]

print("\n📦 Optional Packages:")
for package, name in optional:
    try:
        __import__(package)
        print(f"✅ {name}: Installed")
    except ImportError:
        print(f"⚠️ {name}: Not installed (optional)")

print("\n" + "=" * 50)
if all_good:
    print("🎉 Core installation successful!")
    print("\nTo start the application:")
    print("  Backend: uvicorn backend.api.main:app --reload --port 8000")
    print("  Frontend: streamlit run frontend/app.py --server.port 8501")
else:
    print("⚠️ Some packages are missing. Please check the installation.")

print("\n💡 If TensorFlow is missing, you can still use Random Forest models!")
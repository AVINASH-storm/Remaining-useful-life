# RULEnsemble Predict Error Fix - Complete Testing Guide

This guide provides step-by-step instructions to test and verify the fix for the `'RULEnsemble' object has no attribute 'predict'` error.

## 🎯 Overview of Fix

The error was fixed by implementing:
1. **Enhanced ensemble loading** with better error handling and validation
2. **Improved predict method** with comprehensive checks and fallbacks  
3. **Detailed logging** for debugging and monitoring
4. **API-level validation** with explicit predict method checks

## 🧪 Testing Strategy

We have created multiple test scripts to validate the fix from different angles:

### 1. Individual Model Testing (`test_individual_models.py`)
Tests LSTM and Random Forest models separately before ensemble testing.

### 2. Ensemble Integration Testing (`test_ensemble_fix.py`)
Comprehensive test of the complete ensemble system.

### 3. API Endpoint Testing (`test_api_fix.py`)
Tests the backend API endpoints with ensemble predictions.

## 📋 Step-by-Step Testing Instructions

### Step 1: Run Individual Model Tests

```bash
# Test LSTM and Random Forest models separately
python test_individual_models.py
```

**Expected Output:**
```
🎉 ALL INDIVIDUAL MODEL TESTS PASSED!
```

**What this tests:**
- Model loading capabilities
- Individual model predictions
- Model consistency
- Feature compatibility

### Step 2: Run Ensemble Integration Tests

```bash
# Test the complete ensemble system
python test_ensemble_fix.py
```

**Expected Output:**
```
🎉 ALL TESTS PASSED - Ensemble fix is working!
```

**What this tests:**
- Ensemble loading with improved error handling
- Ensemble prediction with validation
- Prediction service integration
- Method availability checks

### Step 3: Start Backend API Server

```bash
# Start the backend API
python -m backend.api.main
```

**Expected Output:**
```
Starting Predictive Maintenance API...
API documentation available at /api/v1/docs
```

### Step 4: Run API Endpoint Tests

In a new terminal:

```bash
# Test API endpoints (while server is running)
python test_api_fix.py

# Or with custom URL
python test_api_fix.py --url http://localhost:8000
```

**Expected Output:**
```
🎉 ALL API TESTS PASSED!
```

**What this tests:**
- Health endpoint functionality
- Model loading via API
- Ensemble prediction through API
- Error handling for invalid requests

## 📊 Analyzing Test Results

### Log Files Generated

Each test generates detailed log files:

1. **`ensemble_test_results.log`** - Detailed ensemble test logs
2. **`ensemble_test_results.json`** - Structured test results
3. **`api_test_results.json`** - API test results

### Key Metrics to Check

#### Individual Model Test Metrics
- ✅ Model loading success rate
- ✅ Prediction validity (no NaN values)
- ✅ Prediction reasonableness (positive RUL values)
- ✅ Model consistency across data sizes

#### Ensemble Test Metrics
- ✅ Ensemble loading success
- ✅ Predict method availability
- ✅ Prediction output validity
- ✅ Weighted prediction functionality

#### API Test Metrics
- ✅ Endpoint response codes
- ✅ Prediction response format
- ✅ Processing time benchmarks
- ✅ Error handling effectiveness

## 🔍 Debugging Failed Tests

### Common Issues and Solutions

#### Issue: Model Loading Failures
**Symptoms:** "Model file not found" or loading errors
**Solutions:**
```bash
# Check model file locations
ls -la models/ensemble/ensemble_FD001/

# Verify file integrity
python -c "import joblib; joblib.load('models/ensemble/ensemble_FD001/random_forest_ensemble.joblib')"
```

#### Issue: Prediction Failures
**Symptoms:** "No predictions returned" or NaN predictions
**Solutions:**
```bash
# Check test data format
python -c "
import pandas as pd
df = pd.read_csv('test_data_sample.csv')
print(df.columns)
print(df.dtypes)
"
```

#### Issue: API Connection Errors
**Symptoms:** Connection refused or timeout errors
**Solutions:**
```bash
# Check if server is running
curl http://localhost:8000/api/v1/health

# Check server logs
python -m backend.api.main --log-level DEBUG
```

#### Issue: Memory/Performance Issues
**Symptoms:** Slow predictions or out-of-memory errors
**Solutions:**
```bash
# Monitor memory usage
python -c "
import psutil
print(f'Memory: {psutil.virtual_memory().percent}%')
"

# Test with smaller datasets
# Modify test data in scripts to use fewer rows
```

## 🛠️ Advanced Testing Scenarios

### Load Testing the Ensemble

```python
# Create load test script
import time
import requests
from concurrent.futures import ThreadPoolExecutor

def stress_test_semble(num_requests=10):
    """Stress test ensemble endpoint"""
    
    def make_request():
        response = requests.post('http://localhost:8000/api/v1/predict', json={
            "subset": "FD001",
            "model_type": "ensemble",
            "engine_data": [{"unit_id": 1, "time_cycle": 1, ...}]
        })
        return response.status_code == 200
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(make_request) for _ in range(num_requests)]
        results = [f.result() for f in futures]
    
    success_rate = sum(results) / len(results)
    print(f"Success rate: {success_rate:.1%}")
```

### Edge Case Testing

```python
# Test edge cases
edge_cases = [
    {"subset": "FD001", "model_type": "ensemble", "engine_data": []},  # Empty data
    {"subset": "FD001", "model_type": "ensemble", "engine_data": [{"unit_id": 99999}]},  # Unknown unit
    {"subset": "INVALID", "model_type": "ensemble", "engine_data": [...]},  # Invalid subset
]

for case in edge_cases:
    response = requests.post('http://localhost:8000/api/v1/predict', json=case)
    print(f"Edge case response: {response.status_code}")
```

## 📈 Performance Benchmarks

### Expected Performance Metrics

| Metric | Target | Acceptable Range |
|---------|--------|------------------|
| Model Loading Time | < 5s | < 10s |
| Prediction Time (single) | < 1s | < 2s |
| Prediction Time (batch) | < 2s | < 5s |
| API Response Time | < 3s | < 10s |
| Memory Usage | < 2GB | < 4GB |

### Performance Testing Commands

```bash
# Benchmark individual models
python -c "
import time
from models.ensemble.ensemble import RULEnsemble
e = RULEnsemble()
e.load_ensemble('models/ensemble/ensemble_FD001')

# Time prediction
start = time.time()
e.predict(test_data)
print(f'Prediction time: {time.time() - start:.3f}s')
"

# Memory profiling
python -m memory_profiler test_ensemble_fix.py
```

## 🚨 Troubleshooting Guide

### Quick Diagnosis Checklist

1. **✅ Check Python Environment**
   ```bash
   python --version
   pip list | grep -E "(tensorflow|scikit-learn|pandas|numpy)"
   ```

2. **✅ Verify Model Files**
   ```bash
   find models/ensemble/ -name "*.h5" -o -name "*.joblib"
   ```

3. **✅ Test Basic Imports**
   ```bash
   python -c "from models.ensemble.ensemble import RULEnsemble; print('✅ Import OK')"
   ```

4. **✅ Check API Server**
   ```bash
   curl -X GET http://localhost:8000/api/v1/health
   ```

### Log Analysis Commands

```bash
# Check ensemble test logs
grep "FAIL\|ERROR" ensemble_test_results.log

# Check API test results
jq '.[] | select(.passed == false)' api_test_results.json

# Monitor real-time logs
tail -f ensemble_test_results.log | grep -E "(PASS|FAIL|ERROR)"
```

## ✅ Success Criteria

The fix is considered successful when:

1. **All test scripts pass** with 100% success rate
2. **No "predict method missing" errors** in logs
3. **API endpoints respond correctly** with valid predictions
4. **Performance metrics** are within acceptable ranges
5. **Error handling** works properly for invalid inputs

## 🎯 Final Validation

Run this final validation command:

```bash
# Complete validation script
python -c "
print('=== FINAL VALIDATION ===')

# Test 1: Import
try:
    from models.ensemble.ensemble import RULEnsemble
    ensemble = RULEnsemble()
    ensemble.load_ensemble('models/ensemble/ensemble_FD001')
    print('✅ Ensemble loading works')
except Exception as e:
    print(f'❌ Ensemble loading failed: {e}')
    exit(1)

# Test 2: Predict method
if hasattr(ensemble, 'predict'):
    print('✅ Predict method exists')
else:
    print('❌ Predict method missing')
    exit(1)

# Test 3: Prediction
try:
    import pandas as pd
    df = pd.DataFrame({'unit_nr': [1], 'time_cycle': [1], 'sensor_2': [500]})
    pred = ensemble.predict(df)
    print(f'✅ Prediction works: {pred.shape}')
except Exception as e:
    print(f'❌ Prediction failed: {e}')
    exit(1)

print('🎉 ALL VALIDATIONS PASSED!')
"
```

This comprehensive testing approach ensures the RULEnsemble predict error fix is working correctly and will handle production usage reliably.
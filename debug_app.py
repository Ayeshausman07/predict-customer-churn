# debug_app.py - Create this file to debug
import pickle
import pandas as pd

# Check what's in the models
print("Checking model files...")
try:
    with open('models/churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✓ Model loaded successfully")
    
    with open('models/label_encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    print(f"✓ Encoders loaded: {list(encoders.keys())}")
    
    with open('models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    print(f"✓ Feature names: {feature_names}")
    
    # Test prediction
    print("\nTesting prediction with sample data...")
    
    # Create a sample input
    sample_data = {
        'gender': 1,
        'SeniorCitizen': 0,
        'Partner': 1,
        'Dependents': 0,
        'tenure': 12,
        'PhoneService': 1,
        'MultipleLines': 2,
        'InternetService': 1,
        'OnlineSecurity': 2,
        'OnlineBackup': 2,
        'DeviceProtection': 2,
        'TechSupport': 2,
        'StreamingTV': 2,
        'StreamingMovies': 2,
        'Contract': 0,
        'PaperlessBilling': 1,
        'PaymentMethod': 0,
        'MonthlyCharges': 65.0,
        'TotalCharges': 1000.0
    }
    
    # Create DataFrame with correct column order
    import pandas as pd
    sample_df = pd.DataFrame([sample_data])
    
    # Ensure all feature names are present
    for col in feature_names:
        if col not in sample_df.columns:
            sample_df[col] = 0
    
    sample_df = sample_df[feature_names]
    
    # Try prediction
    prediction = model.predict(sample_df)[0]
    probability = model.predict_proba(sample_df)[0][1]
    
    print(f"✓ Prediction: {prediction} (Churn: {prediction == 1})")
    print(f"✓ Probability: {probability:.2%}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
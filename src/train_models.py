import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import joblib
import os

def load_and_prepare_data():
    """Load and prepare data for training"""
    print("Loading data...")
    df = pd.read_csv('data/farm_data.csv')
    
    # Encode categorical variables
    le_crop = LabelEncoder()
    le_soil = LabelEncoder()
    
    df['crop_encoded'] = le_crop.fit_transform(df['crop_type'])
    df['soil_encoded'] = le_soil.fit_transform(df['soil_type'])
    
    # Save encoders
    joblib.dump(le_crop, 'models/crop_encoder.pkl')
    joblib.dump(le_soil, 'models/soil_encoder.pkl')
    
    print("✓ Data loaded and encoded")
    return df, le_crop, le_soil

def train_yield_predictor(df):
    """Train model to predict crop yield"""
    print("\n=== Training Yield Prediction Model ===")
    
    # Features for yield prediction
    feature_cols = ['temperature', 'rainfall', 'humidity', 'ph_level',
                   'nitrogen', 'phosphorus', 'potassium', 'irrigation',
                   'fertilizer_usage', 'pesticide_usage', 'farm_size',
                   'crop_encoded', 'soil_encoded']
    
    X = df[feature_cols]
    y = df['yield_per_hectare']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"✓ Mean Absolute Error: {mae:.3f} tons/hectare")
    print(f"✓ R² Score: {r2:.3f}")
    
    # Save model and scaler
    joblib.dump(model, 'models/yield_model.pkl')
    joblib.dump(scaler, 'models/yield_scaler.pkl')
    print("✓ Model saved to models/yield_model.pkl")
    
    return model, scaler

def train_crop_recommender(df):
    """Train model to recommend best crop"""
    print("\n=== Training Crop Recommendation Model ===")
    
    # Features for crop recommendation
    feature_cols = ['temperature', 'rainfall', 'humidity', 'ph_level',
                   'nitrogen', 'phosphorus', 'potassium', 'irrigation',
                   'soil_encoded']
    
    X = df[feature_cols]
    y = df['crop_encoded']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✓ Accuracy: {accuracy:.3f}")
    
    # Save model and scaler
    joblib.dump(model, 'models/crop_model.pkl')
    joblib.dump(scaler, 'models/crop_scaler.pkl')
    print("✓ Model saved to models/crop_model.pkl")
    
    return model, scaler

def train_profit_predictor(df):
    """Train model to predict profit"""
    print("\n=== Training Profit Prediction Model ===")
    
    # Features for profit prediction
    feature_cols = ['temperature', 'rainfall', 'humidity', 'ph_level',
                   'nitrogen', 'phosphorus', 'potassium', 'irrigation',
                   'fertilizer_usage', 'pesticide_usage', 'farm_size',
                   'crop_encoded', 'soil_encoded']
    
    X = df[feature_cols]
    y = df['profit_per_hectare']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"✓ Mean Absolute Error: ${mae:.2f}/hectare")
    print(f"✓ R² Score: {r2:.3f}")
    
    # Save model and scaler
    joblib.dump(model, 'models/profit_model.pkl')
    joblib.dump(scaler, 'models/profit_scaler.pkl')
    print("✓ Model saved to models/profit_model.pkl")
    
    return model, scaler

def main():
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Load data
    df, le_crop, le_soil = load_and_prepare_data()
    
    # Train all models
    yield_model, yield_scaler = train_yield_predictor(df)
    crop_model, crop_scaler = train_crop_recommender(df)
    profit_model, profit_scaler = train_profit_predictor(df)
    
    print("\n" + "="*50)
    print("✓ All models trained successfully!")
    print("="*50)

if __name__ == "__main__":
    main()
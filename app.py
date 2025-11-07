from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load all models and encoders
yield_model = joblib.load('models/yield_model.pkl')
yield_scaler = joblib.load('models/yield_scaler.pkl')
crop_model = joblib.load('models/crop_model.pkl')
crop_scaler = joblib.load('models/crop_scaler.pkl')
profit_model = joblib.load('models/profit_model.pkl')
profit_scaler = joblib.load('models/profit_scaler.pkl')
crop_encoder = joblib.load('models/crop_encoder.pkl')
soil_encoder = joblib.load('models/soil_encoder.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.json
        
        # Extract features
        temperature = float(data['temperature'])
        rainfall = float(data['rainfall'])
        humidity = float(data['humidity'])
        ph_level = float(data['ph_level'])
        nitrogen = float(data['nitrogen'])
        phosphorus = float(data['phosphorus'])
        potassium = float(data['potassium'])
        irrigation = int(data['irrigation'])
        fertilizer_usage = float(data['fertilizer_usage'])
        pesticide_usage = float(data['pesticide_usage'])
        farm_size = float(data['farm_size'])
        crop_type = data['crop_type']
        soil_type = data['soil_type']
        
        # Encode categorical variables
        crop_encoded = crop_encoder.transform([crop_type])[0]
        soil_encoded = soil_encoder.transform([soil_type])[0]
        
        # Prepare features for yield and profit prediction
        features_full = np.array([[
            temperature, rainfall, humidity, ph_level,
            nitrogen, phosphorus, potassium, irrigation,
            fertilizer_usage, pesticide_usage, farm_size,
            crop_encoded, soil_encoded
        ]])
        
        # Predict yield
        features_scaled_yield = yield_scaler.transform(features_full)
        yield_per_hectare = yield_model.predict(features_scaled_yield)[0]
        total_yield = yield_per_hectare * farm_size
        
        # Predict profit
        features_scaled_profit = profit_scaler.transform(features_full)
        profit_per_hectare = profit_model.predict(features_scaled_profit)[0]
        total_profit = profit_per_hectare * farm_size
        
        # Recommend best crop
        features_crop = np.array([[
            temperature, rainfall, humidity, ph_level,
            nitrogen, phosphorus, potassium, irrigation,
            soil_encoded
        ]])
        features_scaled_crop = crop_scaler.transform(features_crop)
        
        # Get probabilities for all crops
        crop_probabilities = crop_model.predict_proba(features_scaled_crop)[0]
        crop_classes = crop_encoder.classes_
        
        # Get top 3 recommended crops
        top_3_indices = np.argsort(crop_probabilities)[-3:][::-1]
        recommendations = [
            {
                'crop': crop_classes[i],
                'confidence': float(crop_probabilities[i] * 100)
            }
            for i in top_3_indices
        ]
        
        # Prepare response
        response = {
            'success': True,
            'predictions': {
                'yield_per_hectare': round(yield_per_hectare, 2),
                'total_yield': round(total_yield, 2),
                'profit_per_hectare': round(profit_per_hectare, 2),
                'total_profit': round(total_profit, 2),
                'selected_crop': crop_type,
                'recommended_crops': recommendations
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/recommend_crop', methods=['POST'])
def recommend_crop():
    try:
        data = request.json
        
        # Prepare features for crop recommendation
        features = np.array([[
            float(data['temperature']),
            float(data['rainfall']),
            float(data['humidity']),
            float(data['ph_level']),
            float(data['nitrogen']),
            float(data['phosphorus']),
            float(data['potassium']),
            int(data['irrigation']),
            soil_encoder.transform([data['soil_type']])[0]
        ]])
        
        features_scaled = crop_scaler.transform(features)
        
        # Get probabilities
        probabilities = crop_model.predict_proba(features_scaled)[0]
        crops = crop_encoder.classes_
        
        # Get all crops with probabilities
        all_recommendations = [
            {
                'crop': crops[i],
                'confidence': float(probabilities[i] * 100)
            }
            for i in range(len(crops))
        ]
        
        # Sort by confidence
        all_recommendations.sort(key=lambda x: x['confidence'], reverse=True)
        
        return jsonify({
            'success': True,
            'recommendations': all_recommendations
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True)
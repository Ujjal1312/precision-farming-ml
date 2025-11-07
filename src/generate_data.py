import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Define crop types and their characteristics
crops = ['Wheat', 'Rice', 'Corn', 'Soybean', 'Cotton', 'Barley']

# Base prices per ton (in USD)
base_prices = {
    'Wheat': 250,
    'Rice': 400,
    'Corn': 200,
    'Soybean': 450,
    'Cotton': 1800,
    'Barley': 220
}

# Optimal ranges for each crop
crop_optimal_conditions = {
    'Wheat': {'temp': (15, 25), 'rainfall': (450, 650), 'ph': (6.0, 7.5)},
    'Rice': {'temp': (20, 35), 'rainfall': (1000, 2000), 'ph': (5.5, 7.0)},
    'Corn': {'temp': (20, 30), 'rainfall': (500, 800), 'ph': (5.8, 7.0)},
    'Soybean': {'temp': (20, 30), 'rainfall': (500, 700), 'ph': (6.0, 7.0)},
    'Cotton': {'temp': (21, 30), 'rainfall': (500, 1000), 'ph': (5.8, 8.0)},
    'Barley': {'temp': (12, 20), 'rainfall': (400, 600), 'ph': (6.5, 7.8)}
}

def generate_farm_data(n_samples=5000):
    """Generate synthetic precision farming data"""
    
    data = []
    
    for i in range(n_samples):
        # Random crop selection
        crop = np.random.choice(crops)
        
        # Environmental factors
        temperature = np.random.uniform(10, 40)  # Celsius
        rainfall = np.random.uniform(300, 2200)  # mm per year
        humidity = np.random.uniform(40, 90)  # percentage
        ph_level = np.random.uniform(4.5, 9.0)
        
        # Soil nutrients (NPK - Nitrogen, Phosphorus, Potassium)
        nitrogen = np.random.uniform(20, 100)  # kg/hectare
        phosphorus = np.random.uniform(10, 60)  # kg/hectare
        potassium = np.random.uniform(20, 80)  # kg/hectare
        
        # Farm management factors
        irrigation = np.random.choice([0, 1], p=[0.3, 0.7])  # 0=No, 1=Yes
        fertilizer_usage = np.random.uniform(50, 300)  # kg/hectare
        pesticide_usage = np.random.uniform(1, 15)  # liters/hectare
        
        # Farm characteristics
        farm_size = np.random.uniform(1, 50)  # hectares
        soil_type = np.random.choice(['Clay', 'Sandy', 'Loamy', 'Silt'])
        
        # Calculate yield based on conditions
        optimal = crop_optimal_conditions[crop]
        
        # Base yield (tons per hectare)
        base_yield = {
            'Wheat': 4.5,
            'Rice': 5.0,
            'Corn': 6.0,
            'Soybean': 3.5,
            'Cotton': 2.5,
            'Barley': 4.0
        }[crop]
        
        # Yield calculation factors
        temp_factor = 1.0
        if optimal['temp'][0] <= temperature <= optimal['temp'][1]:
            temp_factor = 1.2
        elif abs(temperature - np.mean(optimal['temp'])) > 10:
            temp_factor = 0.6
        else:
            temp_factor = 0.9
            
        rainfall_factor = 1.0
        if optimal['rainfall'][0] <= rainfall <= optimal['rainfall'][1]:
            rainfall_factor = 1.3
        elif abs(rainfall - np.mean(optimal['rainfall'])) > 500:
            rainfall_factor = 0.5
        else:
            rainfall_factor = 0.85
            
        ph_factor = 1.0
        if optimal['ph'][0] <= ph_level <= optimal['ph'][1]:
            ph_factor = 1.15
        else:
            ph_factor = 0.8
            
        # Nutrient factor
        nutrient_factor = (nitrogen / 100 + phosphorus / 60 + potassium / 80) / 3
        nutrient_factor = min(nutrient_factor, 1.2)
        
        # Irrigation bonus
        irrigation_factor = 1.15 if irrigation == 1 else 0.9
        
        # Calculate final yield
        yield_per_hectare = base_yield * temp_factor * rainfall_factor * ph_factor * nutrient_factor * irrigation_factor
        yield_per_hectare = max(yield_per_hectare, 0.5)  # Minimum yield
        yield_per_hectare += np.random.normal(0, 0.3)  # Add some randomness
        
        total_yield = yield_per_hectare * farm_size
        
        # Calculate costs and profit
        seed_cost = farm_size * np.random.uniform(50, 150)
        fertilizer_cost = fertilizer_usage * farm_size * np.random.uniform(1, 3)
        pesticide_cost = pesticide_usage * farm_size * np.random.uniform(5, 15)
        irrigation_cost = farm_size * irrigation * np.random.uniform(100, 300)
        labor_cost = farm_size * np.random.uniform(200, 500)
        
        total_cost = seed_cost + fertilizer_cost + pesticide_cost + irrigation_cost + labor_cost
        
        # Revenue
        price_variation = np.random.uniform(0.85, 1.15)
        revenue = total_yield * base_prices[crop] * price_variation
        
        # Profit
        profit = revenue - total_cost
        profit_per_hectare = profit / farm_size
        
        # Append to data
        data.append({
            'crop_type': crop,
            'temperature': round(temperature, 2),
            'rainfall': round(rainfall, 2),
            'humidity': round(humidity, 2),
            'ph_level': round(ph_level, 2),
            'nitrogen': round(nitrogen, 2),
            'phosphorus': round(phosphorus, 2),
            'potassium': round(potassium, 2),
            'irrigation': irrigation,
            'fertilizer_usage': round(fertilizer_usage, 2),
            'pesticide_usage': round(pesticide_usage, 2),
            'farm_size': round(farm_size, 2),
            'soil_type': soil_type,
            'yield_per_hectare': round(yield_per_hectare, 2),
            'total_yield': round(total_yield, 2),
            'total_cost': round(total_cost, 2),
            'revenue': round(revenue, 2),
            'profit': round(profit, 2),
            'profit_per_hectare': round(profit_per_hectare, 2)
        })
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    print("Generating synthetic farm data...")
    df = generate_farm_data(5000)
    
    # Save to CSV
    df.to_csv('data/farm_data.csv', index=False)
    print(f"✓ Generated {len(df)} samples")
    print(f"✓ Saved to data/farm_data.csv")
    print("\nData Preview:")
    print(df.head())
    print("\nData Statistics:")
    print(df.describe())
    print("\nCrop Distribution:")
    print(df['crop_type'].value_counts())
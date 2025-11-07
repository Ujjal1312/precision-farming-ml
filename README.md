# 🌾 Precision Farming ML Tool

A machine learning-powered precision farming tool that predicts crop yield, recommends optimal crops, and estimates profit based on environmental and farm management factors.

## Features

- **Yield Prediction**: Predict crop yield per hectare based on multiple factors
- **Crop Recommendation**: Get AI-powered crop recommendations for your conditions
- **Profit Estimation**: Calculate expected profit based on inputs
- **Interactive Web Interface**: User-friendly Flask web application

## Tech Stack

- Python 3.8+
- Scikit-learn (Machine Learning)
- Flask (Web Framework)
- Pandas & NumPy (Data Processing)
- Random Forest Models

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/precision-farming-ml.git
cd precision-farming-ml
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Generate training data:
```bash
python src/generate_data.py
```

5. Train models:
```bash
python src/train_models.py
```

6. Run the application:
```bash
python app.py
```

7. Open browser and go to: `http://127.0.0.1:5000`

## Project Structure
```
precision-farming-ml/
├── data/
│   └── farm_data.csv
├── models/
│   ├── yield_model.pkl
│   ├── crop_model.pkl
│   ├── profit_model.pkl
│   └── encoders/
├── src/
│   ├── generate_data.py
│   └── train_models.py
├── templates/
│   └── index.html
├── app.py
├── requirements.txt
└── README.md
```

## Model Performance

- **Yield Prediction**: R² Score > 0.85
- **Crop Recommendation**: Accuracy > 80%
- **Profit Prediction**: R² Score > 0.82

## Usage

1. Enter farm conditions (temperature, rainfall, soil pH, etc.)
2. Specify farm management practices (irrigation, fertilizer usage)
3. Click "Predict Results"
4. View predictions for yield, profit, and crop recommendations

## Contributing

Pull requests are welcome! For major changes, please open an issue first.

## License

MIT

## Author

Ujjal Samanta

## way to run 

Step 1: Open CMD and go to your project
cd C:\Users\ujjal\OneDrive\Desktop\precision-farming-ml

Step 2: Activate venv and run the app
venv\Scripts\activate.bat
python app.py
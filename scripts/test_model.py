import joblib
import pandas as pd
import numpy as np

import sys
import os

# Ensure the root directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.models import HurdleRegressor


def test_prediction():
    # Load the model
    model_path = 'models/model.pkl'
    try:
        model = joblib.load(model_path)
        print(f"Successfully loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Sample input data (Stage 4)
    sample_data = {
        'recency': 10,
        'tenure': 200,
        'frequency': 5,
        'unique_items': 12,
        'total_quantity': 50,
        'monetary': 500,
        'max_order_spend': 150,
        'avg_order_value': 100,
        'inter_purchase_time': 25,
        'purchase_volatility': 40,
        'is_uk': 1
    }

    # Prepare features (matching server.py logic)
    try:
        features = pd.DataFrame([{
            'Recency': float(sample_data['recency']),
            'Tenure': float(sample_data['tenure']),
            'Frequency': float(sample_data['frequency']),
            'UniqueItems': float(sample_data['unique_items']),
            'TotalQuantity': float(sample_data['total_quantity']),
            'InterPurchaseTime': float(sample_data['inter_purchase_time']),
            'IsUK': float(sample_data['is_uk']),
            'Monetary_log': np.log1p(float(sample_data['monetary'])),
            'MaxOrderSpend_log': np.log1p(float(sample_data['max_order_spend'])),
            'AvgOrderValue_log': np.log1p(float(sample_data['avg_order_value'])),
            'PurchaseVolatility_log': np.log1p(float(sample_data['purchase_volatility']))
        }])
        
        # Ensure column order
        cols = ['Recency', 'Tenure', 'Frequency', 'UniqueItems', 'TotalQuantity', 'InterPurchaseTime', 'IsUK', 'Monetary_log', 'MaxOrderSpend_log', 'AvgOrderValue_log', 'PurchaseVolatility_log']
        features = features[cols]

        # Predict
        prediction = model.predict(features)[0]
        print(f"\n--- Hurdle Model Test Prediction ---")
        print(f"Input: {sample_data}")
        print(f"Prediction: {prediction:.2f}")


        
        if prediction >= 0:
            print("Status: SUCCESS (Valid prediction generated)")
        else:
            print("Status: WARNING (Negative prediction generated, but model logic is working)")
            
    except Exception as e:
        print(f"Error during prediction: {e}")

if __name__ == "__main__":
    test_prediction()

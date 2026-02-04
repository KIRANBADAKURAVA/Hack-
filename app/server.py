from flask import Flask, request, jsonify, send_from_directory
import joblib
import pandas as pd
import sys
import os
import numpy as np

# Ensure the root directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.models import HurdleRegressor


app = Flask(__name__, static_folder='static')

# Load the model
model = joblib.load('models/model.pkl')

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Features: [Recency, Tenure, Frequency, UniqueItems, TotalQuantity, InterPurchaseTime, IsUK, Monetary_log, MaxOrderSpend_log, AvgOrderValue_log, PurchaseVolatility_log]
        features = pd.DataFrame([{
            'Recency': float(data.get('recency', 0)),
            'Tenure': float(data.get('tenure', data.get('recency', 0))),
            'Frequency': float(data.get('frequency', 1)),
            'UniqueItems': float(data.get('unique_items', 1)),
            'TotalQuantity': float(data.get('total_quantity', data.get('frequency', 1))),
            'InterPurchaseTime': float(data.get('inter_purchase_time', 0)),
            'IsUK': float(data.get('is_uk', 1)),
            'Monetary_log': np.log1p(float(data.get('monetary', 0))),
            'MaxOrderSpend_log': np.log1p(float(data.get('max_order_spend', data.get('monetary', 0)))),
            'AvgOrderValue_log': np.log1p(float(data.get('avg_order_value', float(data.get('monetary', 0))/max(1, float(data.get('frequency', 1)))))),
            'PurchaseVolatility_log': np.log1p(float(data.get('purchase_volatility', 0)))
        }])
        
        # Ensure column order matches training
        cols = ['Recency', 'Tenure', 'Frequency', 'UniqueItems', 'TotalQuantity', 'InterPurchaseTime', 'IsUK', 'Monetary_log', 'MaxOrderSpend_log', 'AvgOrderValue_log', 'PurchaseVolatility_log']
        features = features[cols]
        
        prediction = model.predict(features)[0]
        
        return jsonify({
            'success': True,
            'prediction': max(0.0, round(float(prediction), 2))
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)


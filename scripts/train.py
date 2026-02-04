import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor, XGBClassifier
from sklearn.base import BaseEstimator, RegressorMixin
import sys
import os

# Ensure the root directory is in the path so we can import scripts.models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.models import HurdleRegressor


def train():
    print("Loading processed data...")
    df = pd.read_csv('data/processed_data.csv')
    
    # Remove CustomerID 0
    df = df[df['CustomerID'] > 0]
    
    # Features
    features_to_use = [
        'Recency', 'Tenure', 'Frequency', 'UniqueItems', 'TotalQuantity', 
        'InterPurchaseTime', 'PurchaseVolatility', 'IsUK',
        'Monetary', 'MaxOrderSpend', 'AvgOrderValue'
    ]
    X = df[features_to_use].copy()
    y = df['target_spend_30d']
    
    # Feature Engineering: Log Transformation
    print("Applying log transformation to monetary features...")
    monetary_cols = ['Monetary', 'MaxOrderSpend', 'AvgOrderValue', 'PurchaseVolatility']
    for col in monetary_cols:
        X[f'{col}_log'] = np.log1p(X[col])
    
    X_processed = X.drop(columns=monetary_cols)
    
    # Outlier Handling: Cap the target spend
    cap = y.quantile(0.995)
    print(f"Capping target spend at 99.5th percentile: {cap}")
    y_capped = y.clip(upper=cap)
    
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y_capped, test_size=0.2, random_state=42)
    
    print("\nBuilding Hurdle Model Strategy...")
    
    # 1. Stage 1: XGBoost Classifier
    print("Tuning Stage 1: XGBClassifier...")
    clf = XGBClassifier(random_state=42, n_estimators=100, max_depth=3, learning_rate=0.05)
    
    # 2. Stage 2: Stacking Regressor (XGB + RF meta-modeled by Ridge)
    print("Tuning Stage 2: StackingRegressor...")
    estimators = [
        ('xgb', XGBRegressor(random_state=42, n_estimators=200, max_depth=4, learning_rate=0.05)),
        ('rf', RandomForestRegressor(random_state=42, n_estimators=100, max_depth=10))
    ]
    stack = StackingRegressor(estimators=estimators, final_estimator=RidgeCV())
    
    # Create Hurdle Model
    hurdle_model = HurdleRegressor(classifier=clf, regressor=stack)
    
    final_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', hurdle_model)
    ])
    
    print("Fitting Final Hurdle Model...")
    final_pipeline.fit(X_train, y_train)
    
    # Evaluation
    def evaluate(name, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        print(f"--- {name} Results ---")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.2f}")
        return mae, rmse, r2

    preds = final_pipeline.predict(X_test)
    evaluate("Hurdle Model (Stage 4)", y_test, preds)
    
    # Save the model
    model_path = 'models/model.pkl'
    joblib.dump(final_pipeline, model_path)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train()



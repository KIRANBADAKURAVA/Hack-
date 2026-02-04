import pandas as pd
import numpy as np
from datetime import timedelta

def preprocess():
    print("Loading data...")
    # Loading data with semicolon separator and comma for decimals
    df = pd.read_csv('data/OnlineRetail.csv', sep=';', decimal=',')
    
    # Preprocessing
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], format='%d.%m.%Y %H:%M')
    df = df.dropna(subset=['CustomerID'])
    df['CustomerID'] = df['CustomerID'].astype(int)
    
    # Filter for positive quantity and unit price (ignore returns for simplicity in this baseline)
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    
    # Calculate Total Spend
    df['TotalSpend'] = df['Quantity'] * df['UnitPrice']
    
    max_date = df['InvoiceDate'].max()
    cutoff_date = max_date - timedelta(days=30)
    
    print(f"Max Date: {max_date}")
    print(f"Cutoff Date: {cutoff_date}")
    
    history_df = df[df['InvoiceDate'] < cutoff_date]
    future_df = df[df['InvoiceDate'] >= cutoff_date]
    
    print("Calculating features from history...")
    # 1. Basic Aggregations
    features = history_df.groupby('CustomerID').agg({
        'InvoiceDate': [
            lambda x: (cutoff_date - x.max()).days, # Recency
            lambda x: (cutoff_date - x.min()).days, # Tenure
            lambda x: x.sort_values().diff().mean().days if len(x) > 1 else 0 # InterPurchaseTime (approx)
        ],
        'InvoiceNo': 'nunique', # Frequency
        'TotalSpend': ['sum', 'max', 'std'], # Monetary, MaxOrderSpend, Volatility
        'StockCode': 'nunique', # UniqueItems
        'Quantity': 'sum', # TotalQuantity
        'Country': lambda x: 1 if x.iloc[0] == 'United Kingdom' else 0 # IsUK
    }).reset_index()
    
    features.columns = [
        'CustomerID', 'Recency', 'Tenure', 'InterPurchaseTime', 'Frequency', 
        'Monetary', 'MaxOrderSpend', 'PurchaseVolatility', 'UniqueItems', 
        'TotalQuantity', 'IsUK'
    ]
    
    # Fill NaN volatility (customers with 1 order) with 0
    features['PurchaseVolatility'] = features['PurchaseVolatility'].fillna(0)
    features['InterPurchaseTime'] = features['InterPurchaseTime'].fillna(0)
    
    # Add Avg Ticket Size
    features['AvgOrderValue'] = features['Monetary'] / features['Frequency']
    
    print("Calculating target variable...")
    # Target Variable: Spend in the next 30 days
    targets = future_df.groupby('CustomerID')['TotalSpend'].sum().reset_index()
    targets.columns = ['CustomerID', 'target_spend_30d']
    
    # Merge features and target
    final_df = pd.merge(features, targets, on='CustomerID', how='left')
    final_df['target_spend_30d'] = final_df['target_spend_30d'].fillna(0)
    
    # Target for Stage 1 (Classifier)
    final_df['will_spend_30d'] = (final_df['target_spend_30d'] > 0).astype(int)
    
    # Save processed data
    final_df.to_csv('data/processed_data.csv', index=False)

    print(f"Processed data saved to data/processed_data.csv. Shape: {final_df.shape}")
    print("\nSample Data:")
    print(final_df.head())
    
    print("\nDescriptive Stats:")
    print(final_df.describe())

if __name__ == "__main__":
    preprocess()

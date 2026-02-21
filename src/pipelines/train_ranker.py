import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import yaml

def train():
    # Load config to get the dynamic path
    with open("config/settings.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config['data_params']['raw_path']
    print(f"📖 Loading data from: {data_path}")

    # 1. Load data & sort
    df = pd.read_csv(data_path).sort_values("query_id")
    
    # 2. Training Split
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    X_train = train_df.drop(['clicked', 'query_id'], axis=1)
    y_train = train_df['clicked']
    groups_train = train_df.groupby("query_id").size().to_numpy()

    # 3. Train Ranker
    print("🚀 Training XGBoost Ranker...")
    ranker = xgb.XGBRanker(objective="rank:pairwise", n_estimators=100, random_state=42)
    ranker.fit(X_train, y_train, group=groups_train)

    # 4. Save
    os.makedirs("models", exist_ok=True)
    joblib.dump(ranker, "models/baseline_ranker.pkl")
    print("✅ Model saved to models/baseline_ranker.pkl")

if __name__ == "__main__":
    train()
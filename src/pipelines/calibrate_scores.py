import pandas as pd
import numpy as np
import joblib
import os
import yaml
from sklearn.isotonic import IsotonicRegression
from src.utils.metrics import calculate_ece

def calibrate():
    # Load config to get the dynamic path
    with open("config/settings.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config['data_params']['raw_path']
    print(f"📖 Calibrating using data from: {data_path}")

    # 1. Load Data and Baseline Model
    df = pd.read_csv(data_path).sort_values("query_id")
    ranker = joblib.load("models/baseline_ranker.pkl")
    
    # 2. Use the Validation Set (60% to 80% slice)
    # This ensures the calibrator sees data the ranker hasn't "memorized"
    val_start = int(len(df) * 0.6)
    val_end = int(len(df) * 0.8)
    val_df = df.iloc[val_start:val_end]
    
    X_val = val_df.drop(['clicked', 'query_id'], axis=1)
    y_val = val_df['clicked']

    # 3. Get raw scores and train the calibrator
    raw_scores = ranker.predict(X_val)
    
    print("🎯 Training Isotonic Calibrator...")
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw_scores, y_val)

    # 4. Save the calibrator
    os.makedirs("models", exist_ok=True)
    joblib.dump(calibrator, "models/isotonic_calibrator.pkl")
    
    # 5. Quick check on Validation ECE
    calibrated_probs = calibrator.transform(raw_scores)
    new_ece = calculate_ece(y_val.values, calibrated_probs)
    print(f"✅ Calibrator saved. Validation ECE: {round(new_ece, 4)}")

if __name__ == "__main__":
    calibrate()
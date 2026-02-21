import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

def create_high_signal_data():
    print("🚀 Generating 500k rows of High-Signal CTR data...")
    np.random.seed(42)
    n_rows = 500000
    
    # 1. Generate base features
    data = {
        'hour': np.random.randint(0, 24, size=n_rows),
        'banner_pos': np.random.choice([0, 1, 7], size=n_rows),
        'site_category': np.random.choice([0, 1, 2, 3], size=n_rows),
        'device_type': np.random.choice([0, 1, 4, 5], size=n_rows),
        'C15': np.random.choice([320, 300, 216], size=n_rows),
        'C16': np.random.choice([50, 250, 36], size=n_rows)
    }
    df = pd.DataFrame(data)

    # 2. INJECT SIGNAL (The "Secret Sauce")
    # We define a 'score' based on features. Higher score = Higher click probability.
    logit = (
        0.5 * (df['banner_pos'] == 1) + 
        0.8 * (df['site_category'] == 2) + 
        -0.3 * (df['device_type'] == 5) +
        np.random.normal(0, 0.5, n_rows) # Adding some realistic noise
    )
    
    # Convert logit to probability and threshold for a ~15% CTR
    prob = 1 / (1 + np.exp(-logit - 1.8)) 
    df['clicked'] = (np.random.rand(n_rows) < prob).astype(int)
    
    # 3. Create query_id for ranking
    df['query_id'] = np.arange(n_rows) // 10
    
    output_path = "data/processed/real_clicks.csv"
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(output_path, index=False)
    
    actual_ctr = df['clicked'].mean()
    print(f"✅ Success! Created data with {actual_ctr:.2%} actual CTR.")

if __name__ == "__main__":
    create_high_signal_data()
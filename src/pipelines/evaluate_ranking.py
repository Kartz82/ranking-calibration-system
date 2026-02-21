import pandas as pd
import numpy as np
import joblib
import json
import os
import yaml
from src.utils.metrics import calculate_ece, ndcg_score

def evaluate():
    # Load config to get the dynamic path
    with open("config/settings.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config['data_params']['raw_path']
    print(f"📈 Evaluating performance on: {data_path}")

    # 1. Load Data and Artifacts
    df = pd.read_csv(data_path).sort_values("query_id")
    ranker = joblib.load("models/baseline_ranker.pkl")
    calibrator = joblib.load("models/isotonic_calibrator.pkl")
    
    # 2. Use the Test Set (Last 20% of data)
    test_df = df.iloc[int(len(df)*0.8):]
    
    # Align features (using the trick from the visualizer)
    model_features = ranker.get_booster().feature_names
    X_test = test_df[model_features]
    y_test = test_df['clicked'].values
    queries_test = test_df['query_id'].values

    # 3. Generate Predictions
    raw_scores = ranker.predict(X_test)
    baseline_probs = 1 / (1 + np.exp(-raw_scores))
    calibrated_probs = calibrator.transform(raw_scores)

    # 4. Calculate Metrics
    # Note: We use raw_scores for NDCG as it's a ranking metric
    m_ndcg = ndcg_score(y_test, raw_scores, queries_test)
    base_ece = calculate_ece(y_test, baseline_probs)
    cal_ece = calculate_ece(y_test, calibrated_probs)
    
    improvement = ((base_ece - cal_ece) / base_ece) * 100

    report = {
        "Ranking_Quality": {
            "NDCG@10": round(float(m_ndcg), 4)
        },
        "Calibration_Improvement": {
            "Baseline_ECE": round(float(base_ece), 4),
            "Calibrated_ECE": round(float(cal_ece), 4),
            "Error_Reduction_Percentage": f"{round(improvement, 2)}%"
        }
    }

    # 5. FORCE SAVE TO DISK
    output_dir = "reports/metrics"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "final_comparison.json")
    
    with open(output_path, "w") as f:
        json.dump(report, f, indent=4)
    
    print(f"✅ Metrics successfully saved to: {output_path}")
    print(f"📊 Final NDCG@10: {round(m_ndcg, 4)}")

if __name__ == "__main__":
    evaluate()
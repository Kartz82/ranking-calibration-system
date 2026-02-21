import pandas as pd
import numpy as np
import joblib
import yaml
import matplotlib.pyplot as plt
import os
from src.utils.metrics import calculate_ece

def visualize():
    # 1. Load Config to get the dynamic path
    with open("config/settings.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    data_path = config['data_params']['raw_path']
    print(f"📖 Visualizing for data: {data_path}")

    # 2. Load Artifacts
    df = pd.read_csv(data_path).sort_values("query_id")
    ranker = joblib.load("models/baseline_ranker.pkl")
    calibrator = joblib.load("models/isotonic_calibrator.pkl")
    
    # 3. Test Set Extraction
    test_df = df.iloc[int(len(df) * 0.8):]
    y_test = test_df['clicked'].values

    # --- FOOL-PROOF FEATURE ALIGNMENT ---
    # This automatically matches the features used during training
    model_features = ranker.get_booster().feature_names
    X_test = test_df[model_features] 
    # ------------------------------------

    # 4. Generate Scores
    raw_scores = ranker.predict(X_test)
    baseline_probs = 1 / (1 + np.exp(-raw_scores))
    calibrated_probs = calibrator.transform(raw_scores)

    # 5. Plotting
    plt.figure(figsize=(10, 6))
    from sklearn.calibration import calibration_curve
    prob_true, prob_pred = calibration_curve(y_test, baseline_probs, n_bins=10)
    cal_true, cal_pred = calibration_curve(y_test, calibrated_probs, n_bins=10)

    plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    plt.plot(prob_pred, prob_true, "s-", label="Baseline (Sigmoid)")
    plt.plot(cal_pred, cal_true, "o-", label="Calibrated (Isotonic)")

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives (Actual)")
    plt.title("Reliability Diagram: Real-World Distribution")
    plt.legend()
    plt.grid(True)

    # 6. SAVE AND CONFIRM
    output_dir = "reports/calibration_plots"
    os.makedirs(output_dir, exist_ok=True)
    save_path = f"{output_dir}/reliability_curve.png"
    plt.savefig(save_path)
    print(f"✅ SUCCESS! Plot saved to: {save_path}") # This tells you it worked!
    plt.show()

if __name__ == "__main__":
    visualize()
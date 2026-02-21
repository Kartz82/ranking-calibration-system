# Ranking & Calibration System

## 1. Overview

The **Ranking & Calibration System** is a high-performance machine learning pipeline that tackles the **“calibration gap”** in click-through rate (CTR) ranking models. It uses a **decoupled architecture**: first optimizing item order with a learning-to-rank model, then **calibrating scores into reliable probabilities** with isotonic regression.

- **Model:** XGBRanker (LambdaMART-style learning-to-rank)  
- **Calibration:** Isotonic Regression on a held-out calibration set  
- **Scale:** 500,000 synthetic CTR impressions (~15% average CTR)  
- **Key Metrics:** NDCG@10 (ranking quality), ECE (Expected Calibration Error)

***

## 2. Project Identity & Results

### Identity

- **Project Name:** Ranking & Calibration Pipeline  
- **Domain:** CTR ranking for ads / recommendations / search  
- **Goal:** Maintain top-tier ranking quality while dramatically improving **probability calibration**.

### Headline Results

| Metric    | Baseline (Raw Model) | Calibrated (Final) | Improvement        |
|-----------|----------------------|--------------------|--------------------|
| NDCG@10   | 0.9652               | 0.9652             | Maintained         |
| ECE (↓)   | 0.3529               | 0.0033             | 99.06% reduction   |

- The baseline **XGBRanker** was **underconfident**: predicted CTRs were systematically lower than observed click rates in high‑probability buckets.  
- A single global **Isotonic Regression** layer corrected this, achieving **near-perfect calibration** without sacrificing ranking performance.

***

## 3. System Architecture

The pipeline is organized as sequential stages: **data → ranking → calibration → evaluation & visualization**.

```mermaid
graph TD
    subgraph Config["Config Layer"]
        CFG["config/settings.yaml<br/>paths, params, seeds"]
    end

    subgraph Data["Data Preparation"]
        RAW["500k Synthetic CTR Rows<br/>query_id, features, clicked"] --> PD["src/pipelines/prepare_data.py<br/>split train / calib / test"]
        CFG --> PD
        PD --> DTRAIN["train dataset"]
        PD --> DCAL["calibration dataset"]
        PD --> DTEST["test dataset"]
    end

    subgraph Ranker["Ranking Model"]
        DTRAIN --> TR["src/pipelines/train_ranker.py<br/>XGBRanker (LambdaMART)"]
        CFG --> TR
        TR --> MODEL["models/baseline_ranker.pkl"]
        MODEL --> SCORES_CAL["raw scores on calib set"]
        MODEL --> SCORES_TEST["raw scores on test set"]
    end

    subgraph Calib["Calibration Layer"]
        SCORES_CAL --> CAL["src/pipelines/calibrate_scores.py<br/>IsotonicRegression"]
        DCAL --> CAL
        CAL --> CALMODEL["models/isotonic_calibrator.pkl"]
        CALMODEL --> PSCORES_TEST["calibrated p(click) on test"]
    end

    subgraph Eval["Evaluation & Reporting"]
        DTEST --> EV["src/pipelines/evaluate_ranking.py"]
        SCORES_TEST --> EV
        PSCORES_TEST --> EV
        EV --> MET["reports/metrics/final_comparison.json"]
        EV --> REL["reports/calibration_plots/reliability_curve.png"]
    end

    CFG --> EV

    classDef config fill:#1e3a8a,stroke:#3b82f6,stroke-width:2px,color:#ffffff;
    classDef data   fill:#0f766e,stroke:#2dd4bf,stroke-width:2px,color:#ffffff;
    classDef model  fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff;
    classDef eval   fill:#111827,stroke:#9ca3af,stroke-width:2px,color:#ffffff;

    class CFG config;
    class RAW,PD,DTRAIN,DCAL,DTEST data;
    class TR,MODEL,SCORES_CAL,SCORES_TEST,CAL,CALMODEL,PSCORES_TEST model;
    class EV,MET,REL eval;
```

***

## 4. Repository Structure

```text
ranking-calibration-system/
├── config/
│   └── settings.yaml                 # data paths, XGB + calib params, seeds
├── data/
│   ├── raw/                          # synthetic CTR data (not committed)
│   └── processed/                    # train/calib/test splits, features
├── models/
│   ├── baseline_ranker.pkl           # trained XGBRanker
│   └── isotonic_calibrator.pkl       # fitted IsotonicRegression
├── reports/
│   ├── metrics/
│   │   └── final_comparison.json     # NDCG/ECE before & after calibration
│   └── calibration_plots/
│       └── reliability_curve.png     # reliability diagram (underconfidence → fixed)
├── src/
│   ├── __init__.py
│   ├── pipelines/
│   │   ├── prepare_data.py           # load → preprocess → sequential split
│   │   ├── train_ranker.py           # fit XGBRanker
│   │   ├── calibrate_scores.py       # fit IsotonicRegression
│   │   ├── evaluate_ranking.py       # compute NDCG@10 & ECE
│   │   └── visualize_results.py      # calibration plots, score histograms
│   └── utils/
│       ├── metrics.py                # ndcg_score, calculate_ece
│       └── __init__.py
├── run_all.sh                        # optional shell script chaining steps
├── requirements.txt
└── README.md
```

***

## 5. Data & Task

- **Data type:** Pointwise CTR data.  
- **One row** represents a single **impression**:

  - `query_id` – identifies the query / request context.  
  - Feature columns – engineered features for the impression (e.g., relevance signals, user/item features).  
  - `clicked` – binary label (0/1) indicating whether the item was clicked.

- **Size:** 500,000 rows of **high-signal synthetic data** constructed to mimic realistic:

  - Average CTR ~15%.  
  - Feature–click correlations (stronger features → higher click likelihood).  

- **Target:** Model \(p(\text{click} \mid \text{query, features})\) and use it for **ranking** and **probability-based decisions** (e.g., pCTR × value).

- **Splitting strategy:** Sequential 80% / 20% split:

  - 80% used for training and calibration (with an internal train/calib division).  
  - 20% held out as **strict test** for NDCG@10 and ECE reporting.

***

## 6. Modeling & Calibration

### 6.1 Ranking Model – XGBRanker

- **Implementation:** `XGBRanker` using **LambdaMART-style** objective.  
- **Training:**

  - Learns to assign higher scores to clicked items within each `query_id`.  
  - Optimizes a ranking loss that correlates strongly with **NDCG@10**.

- **Output:** **Uncalibrated scores**—excellent for *ordering* items, but not necessarily accurate probabilities.

### 6.2 Calibration Model – Isotonic Regression

- **Why decouple?** Ranking models are excellent at **relative order**, but their scores often misrepresent actual click probabilities (under‑ or overconfidence).  
- **Approach:**

  - Apply `sklearn.isotonic.IsotonicRegression` to a **calibration set** (held-out from training).  
  - Input: raw model scores on calibration impressions.  
  - Target: observed `clicked` labels.  
  - Output: a monotonic mapping transforming scores → **calibrated probabilities**.

- **Scope:** One **global calibrator** across all queries/impressions (simple and robust).

```mermaid
graph LR
    S["Raw Model Scores"] --> ISO["IsotonicRegression<br/>fit(score → click)"]
    ISO --> P["Calibrated p(click)"]

    classDef node fill:#7c2d12,stroke:#f97316,stroke-width:2px,color:#ffffff;
    class S,ISO,P node;
```

***

## 7. Evaluation Metrics

### 7.1 Ranking Quality – NDCG@10

- Computed via `ndcg_score` in `src/utils/metrics.py`.  
- Evaluated on the **test set**, using:

  - Ground truth relevance = `clicked` label.  
  - Model scores (either raw or calibrated, depending on the comparison).

- **Result:** NDCG@10 = **0.9652** for both baseline and calibrated models → **ranking quality preserved**.

### 7.2 Calibration Accuracy – Expected Calibration Error (ECE)

- Implemented in `calculate_ece` with **10 equal-width bins** over predicted probabilities:

  1. Bucket predictions into 10 bins based on predicted p(click).  
  2. For each bin, compute:
     - Average predicted probability  
     - Empirical click rate (fraction of clicks)  
  3. ECE = weighted average of absolute differences between these two values.

- **Baseline:** ECE = **0.3529**  
  - Reliability curve lies **above** the diagonal → model **underestimates** true CTR.  

- **Calibrated:** ECE = **0.0033**  
  - Reliability curve nearly coincides with the diagonal.  
  - Indicates **excellent calibration**: predicted probabilities match observed frequencies.

- **Visualization:** `visualize_results.py` generates `reports/calibration_plots/reliability_curve.png`:

  - Blue curve: predicted vs observed.  
  - Diagonal line: ideal calibration.  
  - Before calibration: curve above diagonal (underconfidence).  
  - After calibration: curve tightly aligned with diagonal.

***

## 8. How to Run

### 8.1 Installation

```bash
pip install -r requirements.txt
```

Typical `requirements.txt` entries include:

- `xgboost`  
- `scikit-learn`  
- `pandas`  
- `numpy`  
- `matplotlib`  
- `pyyaml`  
- `joblib`

### 8.2 End-to-End Pipeline

From the project root:

```bash
python3 src/pipelines/prepare_data.py && \
python3 src/pipelines/train_ranker.py && \
python3 src/pipelines/calibrate_scores.py && \
python3 src/pipelines/evaluate_ranking.py
```

This sequence will:

1. **prepare_data.py**  
   - Load raw CTR data from `data/raw/`.  
   - Generate features and create train / calibration / test splits.  
   - Persist processed datasets to `data/processed/`.

2. **train_ranker.py**  
   - Train XGBRanker on the training set.  
   - Save `models/baseline_ranker.pkl`.  
   - Output raw scores for calibration and test sets.

3. **calibrate_scores.py**  
   - Fit `IsotonicRegression` on calibration set scores vs clicks.  
   - Save `models/isotonic_calibrator.pkl`.  
   - Apply calibrator to test scores to get calibrated probabilities.

4. **evaluate_ranking.py**  
   - Compute NDCG@10 and ECE for baseline vs calibrated model.  
   - Save a JSON summary to `reports/metrics/final_comparison.json`.  
   - Call `visualize_results.py` (or equivalent) to produce `reliability_curve.png`.

***

## 9. Engineering Choices

- **YAML-driven configuration:**  
  - `config/settings.yaml` centralizes:
    - File paths  
    - XGBRanker hyperparameters  
    - Calibration settings  
    - Random seeds  
  - This avoids hardcoding and makes the system easy to rerun with different data or model settings.

- **Sequential orchestration via shell:**  
  - Using `&&` ensures **fail-fast behavior**: if any stage fails, later steps are not executed.  
  - Mirrors production DAG behavior (data → model → calibration → evaluation).

- **Model artifacts & reports clearly separated:**  
  - Models under `models/`  
  - Metrics and plots under `reports/`  
  - Makes it easy to plug into a future API or dashboard layer.

***

## 10. Interpretation & Use Cases

- **Decoupled ranking & calibration works:**  
  - Letting **XGBRanker** focus on **relative ordering** preserves NDCG.  
  - Adding a simple isotonic layer fixes probability scaling with minimal complexity.

- **Underconfidence as a business risk:**  
  - An underconfident ranker systematically undervalues high-quality items or ad slots.  
  - After calibration, **pCTR × value**–based decisions (auctions, recommendations, budgets) can rely on **trustworthy probabilities**.

- **Production pattern:**  
  - This architecture is directly applicable to **AdTech auctions**, **search ranking**, and **e‑commerce recommendations**, where **calibrated CTR** feeds into downstream optimizations (bidding, ordering, personalization).

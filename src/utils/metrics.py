from sklearn.metrics import ndcg_score as sklearn_ndcg
import numpy as np

def calculate_ece(y_true, y_prob, n_bins=10):
    """Calculates Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return ece

def ndcg_score(y_true, y_score, query_ids):
    """Custom wrapper to calculate mean NDCG across groups."""
    ndcgs = []
    unique_queries = np.unique(query_ids)
    for qid in unique_queries:
        mask = (query_ids == qid)
        if np.sum(y_true[mask]) > 0:
            # sklearn expects 2D inputs
            score = sklearn_ndcg([y_true[mask]], [y_score[mask]], k=10)
            ndcgs.append(score)
    return np.mean(ndcgs) if ndcgs else 0.0
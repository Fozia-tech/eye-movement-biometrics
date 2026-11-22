import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix

def compute_classification_metrics(y_true, y_probs, k_list=(1, 5, 10)):
    """
    Compute comprehensive multiclass identification metrics.
    y_true: (N,) array of true integer class labels
    y_probs: (N, C) array of predicted probabilities or logits
    """
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    N, C = y_probs.shape

    # Rank-k accuracy
    rank_order = np.argsort(-y_probs, axis=1)
    top1_preds = rank_order[:, 0]

    results = {}
    for k in k_list:
        if k <= C:
            correct_at_k = np.any(rank_order[:, :k] == y_true[:, None], axis=1)
            results[f"Top-{k}"] = float(np.mean(correct_at_k))

    # Sklearn metrics on Top-1
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, top1_preds, average="macro", zero_division=0
    )
    results["Balanced_Acc"] = float(balanced_accuracy_score(y_true, top1_preds))
    results["Macro_Precision"] = float(prec)
    results["Macro_Recall"] = float(rec)
    results["Macro_F1"] = float(f1)

    return results

def compute_cmc_curve(y_true, y_probs, max_rank=20):
    """Compute Cumulative Match Characteristic (CMC) up to max_rank."""
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    rank_order = np.argsort(-y_probs, axis=1)
    
    cmc = []
    for r in range(1, max_rank + 1):
        hit = np.any(rank_order[:, :r] == y_true[:, None], axis=1)
        cmc.append(float(np.mean(hit)))
    return np.array(cmc)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def compute_metrics(y_true, probs, threshold=0.5):
    """Test-set metrics from true labels and predicted pneumonia probabilities."""
    pred = (probs >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, pred)), "precision": float(p),
            "recall": float(r), "f1": float(f), "auc": float(roc_auc_score(y_true, probs))}

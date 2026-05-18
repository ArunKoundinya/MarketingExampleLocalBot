import os
import json
import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)
from src.utils.config import REPORT_PATH
from src.utils.experiment_tracker import log_experiment, print_experiment_table

LIFT_PATH = "artifacts/reports/lift.json"


def _compute_lift(y_test, y_proba, n_deciles=10):
    """
    Decile lift table. Ranks predictions high→low, splits into n_deciles buckets.
    Returns list of dicts per decile plus summary KS and Gini.
    """
    order   = np.argsort(y_proba)[::-1]
    y_sorted = np.array(y_test)[order]
    total_pos = y_sorted.sum()
    total_n   = len(y_sorted)
    if total_pos == 0:
        return [], 0.0, 0.0

    decile_size = total_n // n_deciles
    deciles = []
    cum_pos = 0
    for i in range(n_deciles):
        start = i * decile_size
        end   = start + decile_size if i < n_deciles - 1 else total_n
        chunk = y_sorted[start:end]
        pos_in_chunk = int(chunk.sum())
        cum_pos += pos_in_chunk
        random_expected = (end / total_n) * total_pos
        lift = (cum_pos / total_pos) / ((end) / total_n) if total_n > 0 else 1.0
        deciles.append({
            "decile":           i + 1,
            "n":                int(end - start),
            "positives":        pos_in_chunk,
            "cumulative_pos":   int(cum_pos),
            "capture_rate":     round(cum_pos / total_pos, 4),
            "lift":             round(lift, 4),
        })

    # KS statistic: max separation between cum TPR and cum FPR
    cum_tpr = np.cumsum(y_sorted) / total_pos
    cum_fpr = np.cumsum(1 - y_sorted) / max(total_n - total_pos, 1)
    ks = float(np.max(np.abs(cum_tpr - cum_fpr)))

    # Gini = 2 * AUC - 1
    try:
        from sklearn.metrics import roc_auc_score as _auc
        gini = float(2 * _auc(y_test, y_proba) - 1)
    except Exception:
        gini = 0.0

    return deciles, round(ks, 4), round(gini, 4)


def evaluate_model(model, X_test, y_test, model_name="RandomForest", params=None):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    accuracy = float(accuracy_score(y_test, y_pred))
    auc      = float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None
    report   = classification_report(y_test, y_pred)
    cm       = confusion_matrix(y_test, y_pred)

    # Lift analysis
    deciles, ks, gini = ([], 0.0, 0.0)
    if y_proba is not None:
        deciles, ks, gini = _compute_lift(y_test, y_proba)

    print("=" * 55)
    print(f"  MODEL RESULTS  [{model_name}]")
    print(f"  Accuracy : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    if auc is not None:
        print(f"  ROC-AUC  : {auc:.4f}  |  KS: {ks:.4f}  |  Gini: {gini:.4f}")
    print("=" * 55)
    if deciles:
        print("\nLIFT TABLE (top deciles):")
        print(f"  {'Decile':>6}  {'N':>6}  {'Positives':>9}  {'Capture%':>9}  {'Lift':>6}")
        print("  " + "-" * 42)
        for d in deciles[:5]:
            print(f"  {d['decile']:>6}  {d['n']:>6}  {d['positives']:>9}  "
                  f"{d['capture_rate']*100:>8.1f}%  {d['lift']:>6.2f}x")
        print("=" * 55)
    print("\nClassification Report:")
    print(report)
    print("=" * 55)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "a") as f:
        f.write(f"\n[{model_name}] Accuracy: {accuracy:.4f}" +
                (f"  ROC-AUC: {auc:.4f}  KS: {ks:.4f}  Gini: {gini:.4f}" if auc else "") + "\n")
        f.write("Classification Report:\n" + report)
        f.write("\nConfusion Matrix:\n" + str(cm) + "\n")

    if deciles:
        os.makedirs(os.path.dirname(LIFT_PATH), exist_ok=True)
        with open(LIFT_PATH, "w") as f:
            json.dump({
                "model":    model_name,
                "auc":      auc,
                "ks":       ks,
                "gini":     gini,
                "deciles":  deciles,
            }, f, indent=2)

    metrics = {"accuracy": accuracy}
    if auc is not None:
        metrics["roc_auc"] = auc
        metrics["ks"] = ks
        metrics["gini"] = gini
    log_experiment(model_name, params or {}, metrics)
    print_experiment_table()

    return {"accuracy": accuracy, "roc_auc": auc, "ks": ks, "gini": gini,
            "report": report, "cm": cm.tolist(), "deciles": deciles}

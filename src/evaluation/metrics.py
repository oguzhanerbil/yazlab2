"""
Değerlendirme metrikleri.
Accuracy, Precision, Recall, F1, ROC-AUC hesaplar.
İstatistiksel testler: Wilcoxon ve McNemar.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Temel sınıflandırma metriklerini hesaplar."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except Exception:
            metrics["roc_auc"] = float("nan")
    return metrics


def aggregate_seed_results(
    results: List[Dict[str, float]]
) -> Dict[str, Dict[str, float]]:
    """
    5 seed sonucunu ortalama ± std olarak özetler.
    Returns: {metric: {"mean": ..., "std": ...}}
    """
    if not results:
        return {}
    keys = results[0].keys()
    aggregated = {}
    for key in keys:
        values = [r[key] for r in results if not np.isnan(r.get(key, float("nan")))]
        aggregated[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    return aggregated


def wilcoxon_test(
    scores_a: List[float], scores_b: List[float]
) -> Tuple[float, float]:
    """
    Wilcoxon işaretli sıra testi.
    Returns: (statistic, p_value)
    """
    stat, p = wilcoxon(scores_a, scores_b)
    return float(stat), float(p)


def mcnemar_test(
    y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray
) -> Tuple[float, float]:
    """
    McNemar testi için 2x2 contingency tablosu oluşturur.
    Returns: (statistic, p_value)
    """
    a_correct = (y_pred_a == y_true)
    b_correct = (y_pred_b == y_true)
    # n01: A doğru B yanlış, n10: A yanlış B doğru
    n00 = np.sum(~a_correct & ~b_correct)
    n01 = np.sum(~a_correct & b_correct)
    n10 = np.sum(a_correct & ~b_correct)
    n11 = np.sum(a_correct & b_correct)
    table = np.array([[n11, n10], [n01, n00]])
    result = mcnemar(table, exact=False)
    return float(result.statistic), float(result.pvalue)

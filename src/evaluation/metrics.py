"""
Değerlendirme metrikleri ve istatistiksel testler.

Anomali tespiti bir ikili problemdir ve ilgilenilen sınıf ANOMALİ (1)'dir.
Bu yüzden precision / recall / F1 `average="binary", pos_label=1` ile hesaplanır.
(`average="weighted"` dengesiz veride normal sınıfın skoruna yaklaşır ve
weighted recall matematiksel olarak accuracy'ye eşittir — kullanılmamalıdır.)
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.contingency_tables import mcnemar


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Accuracy, Precision, Recall, F1 (anomali sınıfı), specificity, MCC,
    confusion matrix hücreleri ve (skor verilmişse) ROC-AUC / PR-AUC.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true ({len(y_true)}) ve y_pred ({len(y_pred)}) boyutları uyuşmuyor.")
    if len(y_true) == 0:
        return {"n": 0}

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m: Dict[str, float] = {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if tp + fn == 0:
        # pozitif yoksa recall / F1 tanımsızdır (0 raporlamak yanıltıcı olur)
        m["recall"] = float("nan")
        m["f1"] = float("nan")
    if y_score is not None and len(np.unique(y_true)) == 2:
        y_score = np.asarray(y_score, dtype=float)
        m["roc_auc"] = float(roc_auc_score(y_true, y_score))
        m["pr_auc"] = float(average_precision_score(y_true, y_score))
        # Analiz amaçlı üst sınır: test üzerinde en iyi eşikle F1 (model seçiminde KULLANILMAZ)
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        m["f1_oracle"] = float(np.max(2 * prec * rec / np.clip(prec + rec, 1e-12, None)))
    return m


def aggregate_seed_results(results: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Çoklu seed/fold sonuçlarını mean ± std olarak özetler (NaN'ler atlanır)."""
    if not results:
        return {}
    keys = [k for k, v in results[0].items() if isinstance(v, (int, float))]
    out = {}
    for k in keys:
        vals = np.array([r.get(k, np.nan) for r in results], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals):
            out[k] = {"mean": float(vals.mean()), "std": float(vals.std()),
                      "min": float(vals.min()), "max": float(vals.max()), "count": int(len(vals))}
    return out


def wilcoxon_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> Tuple[float, float]:
    """Eşleştirilmiş Wilcoxon işaretli sıra testi (iki yönlü). Tüm farklar 0 ise p = 1."""
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("Skor listeleri eşit uzunlukta olmalı.")
    if np.allclose(a, b):
        return 0.0, 1.0
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> Dict[str, float]:
    """
    McNemar testi (Dietterich, 1998). b = A doğru & B yanlış, c = A yanlış & B doğru.
    b + c < 25 ise kesin (binom) test, aksi hâlde süreklilik düzeltmeli ki-kare.
    """
    y_true, a, b_ = map(lambda v: np.asarray(v, dtype=int), (y_true, y_pred_a, y_pred_b))
    if not (len(y_true) == len(a) == len(b_)):
        raise ValueError("Array boyutları uyuşmuyor.")
    a_ok, b_ok = a == y_true, b_ == y_true
    n11 = int(np.sum(a_ok & b_ok)); n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok)); n00 = int(np.sum(~a_ok & ~b_ok))
    table = np.array([[n11, n10], [n01, n00]])
    exact = (n10 + n01) < 25
    res = mcnemar(table, exact=exact, correction=True)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "a_correct_b_wrong": n10, "a_wrong_b_correct": n01, "exact": bool(exact)}


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni düzeltilmiş p-değerleri (çoklu karşılaştırma)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj.tolist()

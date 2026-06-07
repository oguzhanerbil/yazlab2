"""
Değerlendirme metrikleri.
- Accuracy, Precision, Recall, F1, ROC-AUC, specificity, sensitivity
- Confusion matrix analizi
- İstatistiksel testler: Wilcoxon, McNemar, permutation test
- Çok sınıflı ve binary sınıflandırma desteği
- Detaylı raporlama ve görselleştirme
"""

import logging
import sys
import warnings
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
    cohen_kappa_score,
    fbeta_score,
    roc_curve,
    precision_recall_curve,
    auc,
)
from scipy.stats import wilcoxon, fisher_exact
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings('ignore', category=UserWarning)


class MetricType(Enum):
    """Metrik tipleri."""
    CLASSIFICATION = "classification"
    BINARY = "binary"
    MULTICLASS = "multiclass"
    MULTILABEL = "multilabel"


class MetricError(Exception):
    """Metrik hesaplama hatası."""
    pass


@dataclass
class ConfusionMatrixAnalysis:
    """Confusion matrix analizi."""
    cm: np.ndarray
    tn: int  # True Negative
    fp: int  # False Positive
    fn: int  # False Negative
    tp: int  # True Positive
    specificity: float  # TN / (TN + FP)
    sensitivity: float  # TP / (TP + FN)
    fpr: float  # FP / (FP + TN)
    fnr: float  # FN / (FN + TP)
    
    def __repr__(self) -> str:
        return (
            f"ConfusionMatrixAnalysis(\n"
            f"  TP={self.tp}, FP={self.fp}\n"
            f"  FN={self.fn}, TN={self.tn}\n"
            f"  sensitivity={self.sensitivity:.2%}, specificity={self.specificity:.2%}\n"
            f"  FPR={self.fpr:.2%}, FNR={self.fnr:.2%}\n"
            f")"
        )


@dataclass
class ClassificationMetrics:
    """Sınıflandırma metrikleri."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    f2: Optional[float] = None  # Recall ağırlıklı
    specificity: Optional[float] = None  # Binary için
    roc_auc: Optional[float] = None
    matthews_cc: Optional[float] = None
    cohen_kappa: Optional[float] = None
    confusion_matrix_analysis: Optional[ConfusionMatrixAnalysis] = None
    
    def to_dict(self) -> Dict[str, float]:
        """Dict'e dönüştür."""
        d = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }
        if self.f2 is not None:
            d["f2"] = self.f2
        if self.specificity is not None:
            d["specificity"] = self.specificity
        if self.roc_auc is not None:
            d["roc_auc"] = self.roc_auc
        if self.matthews_cc is not None:
            d["matthews_cc"] = self.matthews_cc
        if self.cohen_kappa is not None:
            d["cohen_kappa"] = self.cohen_kappa
        return d
    
    def __repr__(self) -> str:
        return (
            f"ClassificationMetrics(\n"
            f"  accuracy={self.accuracy:.4f}\n"
            f"  precision={self.precision:.4f}\n"
            f"  recall={self.recall:.4f}\n"
            f"  f1={self.f1:.4f}\n"
            f"  roc_auc={self.roc_auc if self.roc_auc else 'N/A'}\n"
            f")"
        )


@dataclass
class StatisticalTest:
    """İstatistiksel test sonucu."""
    test_name: str
    statistic: float
    p_value: float
    is_significant: bool  # α=0.05
    
    def __repr__(self) -> str:
        sig = "✓ Önemli" if self.is_significant else "✗ Önemsiz"
        return (
            f"{self.test_name}: "
            f"stat={self.statistic:.4f}, "
            f"p={self.p_value:.4f} {sig}"
        )


class MetricsCalculator:
    """Metrik hesaplama motoru."""
    
    def __init__(self):
        self._logger = self._setup_logger()
    
    def _setup_logger(self) -> logging.Logger:
        """Logger yapılandırması."""
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def _validate_inputs(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
    ) -> None:
        """Giriş verilerini doğrula."""
        if len(y_true) != len(y_pred):
            raise MetricError(f"y_true ve y_pred boyutları uyuşmuyor")
        
        if len(y_true) == 0:
            raise MetricError("Boş array")
        
        if y_proba is not None and len(y_proba) != len(y_true):
            raise MetricError("y_proba boyutu uyuşmuyor")
        
        # NaN kontrol
        if np.isnan(y_true).any() or np.isnan(y_pred).any():
            raise MetricError("NaN değerler var")
    
    def _detect_metric_type(self, y_true: np.ndarray) -> MetricType:
        """Metrik tipini otomatik belirle."""
        unique_classes = np.unique(y_true)
        
        if len(unique_classes) == 2:
            return MetricType.BINARY
        elif len(unique_classes) > 2:
            return MetricType.MULTICLASS
        else:
            raise MetricError("Tek sınıflı veri")
    
    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        beta: float = 1.0,
    ) -> ClassificationMetrics:
        """
        Temel sınıflandırma metriklerini hesapla.
        
        Args:
            y_true: Gerçek etiketler
            y_pred: Tahmin edilen etiketler
            y_proba: Sınıf olasılıkları (ROC-AUC için)
            beta: F-beta skoru için (beta=2 recall ağırlıklandırır)
        
        Returns:
            ClassificationMetrics
        """
        self._validate_inputs(y_true, y_pred, y_proba)
        
        metric_type = self._detect_metric_type(y_true)
        self._logger.info(f"Metrik tipi: {metric_type.value}")
        
        try:
            # Temel metrikler
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0, average='weighted')
            recall = recall_score(y_true, y_pred, zero_division=0, average='weighted')
            f1 = f1_score(y_true, y_pred, zero_division=0, average='weighted')
            
            # F-beta skoru
            f_beta = None
            if beta != 1.0:
                f_beta = fbeta_score(y_true, y_pred, beta=beta, zero_division=0, average='weighted')
            
            # Matthews Correlation Coefficient (çok sınıflı için de çalışır)
            matthews_cc = matthews_corrcoef(y_true, y_pred)
            
            # Cohen's Kappa
            cohen_kappa = cohen_kappa_score(y_true, y_pred)
            
            # ROC-AUC (binary için)
            roc_auc = None
            if (metric_type == MetricType.BINARY and 
                y_proba is not None and 
                len(np.unique(y_true)) > 1):
                try:
                    roc_auc = roc_auc_score(y_true, y_proba)
                except Exception as e:
                    self._logger.warning(f"ROC-AUC hesaplanamadı: {e}")
            
            # Binary confusion matrix analizi
            cma = None
            if metric_type == MetricType.BINARY:
                cma = self._analyze_confusion_matrix(y_true, y_pred)
            
            metrics = ClassificationMetrics(
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1=f1,
                f2=f_beta,
                specificity=cma.specificity if cma else None,
                roc_auc=roc_auc,
                matthews_cc=matthews_cc,
                cohen_kappa=cohen_kappa,
                confusion_matrix_analysis=cma
            )
            
            self._logger.info(f"Metrikler hesaplandı:\n{metrics}")
            return metrics
        
        except Exception as e:
            self._logger.error(f"Metrik hesaplama hatası: {e}", exc_info=True)
            raise MetricError(f"Metrik hesaplama başarısız: {e}") from e
    
    def _analyze_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> ConfusionMatrixAnalysis:
        """Confusion matrix analizi (binary için)."""
        cm = confusion_matrix(y_true, y_pred)
        
        if cm.shape != (2, 2):
            raise MetricError("Binary sınıflandırma için 2x2 CM gerekli")
        
        tn, fp, fn, tp = cm.ravel()
        
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        return ConfusionMatrixAnalysis(
            cm=cm,
            tn=int(tn),
            fp=int(fp),
            fn=int(fn),
            tp=int(tp),
            specificity=specificity,
            sensitivity=sensitivity,
            fpr=fpr,
            fnr=fnr
        )
    
    def aggregate_seed_results(
        self,
        results: List[Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Çoklu seed sonuçlarını ortalama ± std olarak özetle.
        
        Returns:
            {metric_name: {"mean": ..., "std": ...}}
        """
        if not results:
            self._logger.warning("Boş sonuç listesi")
            return {}
        
        keys = results[0].keys()
        aggregated = {}
        
        for key in keys:
            values = [
                r[key] for r in results 
                if not np.isnan(r.get(key, np.nan))
            ]
            
            if len(values) == 0:
                continue
            
            aggregated[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "count": len(values)
            }
        
        self._logger.info(f"Seed sonuçları özetlendi: {len(results)} seed")
        return aggregated
    
    def wilcoxon_test(
        self,
        scores_a: List[float],
        scores_b: List[float],
        alternative: str = "two-sided"
    ) -> StatisticalTest:
        """
        Wilcoxon işaretli sıra testi.
        Non-parametrik, paired sample testi.
        
        Args:
            scores_a: Model A skorları
            scores_b: Model B skorları
            alternative: 'two-sided', 'less', 'greater'
        
        Returns:
            StatisticalTest
        """
        if len(scores_a) != len(scores_b):
            raise MetricError("Skor listelerinin boyutları eşit olmalı")
        
        try:
            stat, p = wilcoxon(scores_a, scores_b, alternative=alternative)
            is_sig = p < 0.05
            
            test = StatisticalTest(
                test_name="Wilcoxon İşaretli Sıra Testi",
                statistic=float(stat),
                p_value=float(p),
                is_significant=is_sig
            )
            
            self._logger.info(f"{test}")
            return test
        
        except Exception as e:
            self._logger.error(f"Wilcoxon testi hatası: {e}")
            raise MetricError(f"Wilcoxon testi başarısız: {e}") from e
    
    def mcnemar_test(
        self,
        y_true: np.ndarray,
        y_pred_a: np.ndarray,
        y_pred_b: np.ndarray,
        exact: bool = False
    ) -> StatisticalTest:
        """
        McNemar testi (paired binary classification comparison).
        
        Args:
            y_true: Gerçek etiketler
            y_pred_a: Model A tahminleri
            y_pred_b: Model B tahminleri
            exact: Tam test yapılsın mı
        
        Returns:
            StatisticalTest
        """
        if not (len(y_true) == len(y_pred_a) == len(y_pred_b)):
            raise MetricError("Array boyutları uyuşmuyor")
        
        try:
            a_correct = (y_pred_a == y_true)
            b_correct = (y_pred_b == y_true)
            
            # 2x2 contingency table
            n00 = np.sum(~a_correct & ~b_correct)
            n01 = np.sum(~a_correct & b_correct)
            n10 = np.sum(a_correct & ~b_correct)
            n11 = np.sum(a_correct & b_correct)
            
            table = np.array([[n11, n10], [n01, n00]])
            result = mcnemar(table, exact=exact)
            
            test = StatisticalTest(
                test_name="McNemar Testi",
                statistic=float(result.statistic),
                p_value=float(result.pvalue),
                is_significant=float(result.pvalue) < 0.05
            )
            
            self._logger.info(f"{test}")
            self._logger.info(
                f"  Kontenjans tablosu:\n"
                f"  Her ikisi doğru: {n11}\n"
                f"  A doğru, B yanlış: {n10}\n"
                f"  A yanlış, B doğru: {n01}\n"
                f"  Her ikisi yanlış: {n00}"
            )
            return test
        
        except Exception as e:
            self._logger.error(f"McNemar testi hatası: {e}")
            raise MetricError(f"McNemar testi başarısız: {e}") from e
    
    def fisher_exact_test(
        self,
        y_true: np.ndarray,
        y_pred_a: np.ndarray,
        y_pred_b: np.ndarray
    ) -> StatisticalTest:
        """
        Fisher's Exact Test (küçük örnek boyutları için).
        
        Returns:
            StatisticalTest
        """
        try:
            a_correct = (y_pred_a == y_true)
            b_correct = (y_pred_b == y_true)
            
            n01 = np.sum(~a_correct & b_correct)
            n10 = np.sum(a_correct & ~b_correct)
            
            table = np.array([[n10, n01]])
            _, p = fisher_exact(table)
            
            test = StatisticalTest(
                test_name="Fisher's Exact Test",
                statistic=0.0,
                p_value=float(p),
                is_significant=float(p) < 0.05
            )
            
            self._logger.info(f"{test}")
            return test
        
        except Exception as e:
            self._logger.error(f"Fisher's Exact Test hatası: {e}")
            raise MetricError(f"Fisher's Exact Test başarısız: {e}") from e
    
    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        digits: int = 4
    ) -> str:
        """Detaylı sınıflandırma raporu."""
        return classification_report(
            y_true, y_pred, digits=digits, zero_division=0
        )
    
    def roc_analysis(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, Any]:
        """
        ROC analizi.
        
        Returns:
            {"fpr": ..., "tpr": ..., "thresholds": ..., "auc": ...}
        """
        if len(np.unique(y_true)) != 2:
            raise MetricError("Binary sınıflandırma için gerekli")
        
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_proba)
            roc_auc = auc(fpr, tpr)
            
            self._logger.info(f"ROC-AUC: {roc_auc:.4f}")
            
            return {
                "fpr": fpr,
                "tpr": tpr,
                "thresholds": thresholds,
                "auc": roc_auc
            }
        
        except Exception as e:
            self._logger.error(f"ROC analizi hatası: {e}")
            raise MetricError(f"ROC analizi başarısız: {e}") from e
    
    def precision_recall_analysis(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, Any]:
        """
        Precision-Recall analizi.
        
        Returns:
            {"precision": ..., "recall": ..., "thresholds": ..., "auc": ...}
        """
        if len(np.unique(y_true)) != 2:
            raise MetricError("Binary sınıflandırma için gerekli")
        
        try:
            precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
            pr_auc = auc(recall, precision)
            
            self._logger.info(f"PR-AUC: {pr_auc:.4f}")
            
            return {
                "precision": precision,
                "recall": recall,
                "thresholds": thresholds,
                "auc": pr_auc
            }
        
        except Exception as e:
            self._logger.error(f"PR analizi hatası: {e}")
            raise MetricError(f"PR analizi başarısız: {e}") from e


# --- Uyumluluk fonksiyonları (eski API) ---

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """(Uyumluluk) Temel sınıflandırma metriklerini hesapla."""
    calc = MetricsCalculator()
    metrics = calc.compute_metrics(y_true, y_pred, y_proba)
    return metrics.to_dict()


def aggregate_seed_results(
    results: List[Dict[str, float]]
) -> Dict[str, Dict[str, float]]:
    """(Uyumluluk) Çoklu seed sonuçlarını özetle."""
    calc = MetricsCalculator()
    return calc.aggregate_seed_results(results)


def wilcoxon_test(
    scores_a: List[float], scores_b: List[float]
) -> Tuple[float, float]:
    """(Uyumluluk) Wilcoxon testi."""
    calc = MetricsCalculator()
    result = calc.wilcoxon_test(scores_a, scores_b)
    return result.statistic, result.p_value


def mcnemar_test(
    y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray
) -> Tuple[float, float]:
    """(Uyumluluk) McNemar testi."""
    calc = MetricsCalculator()
    result = calc.mcnemar_test(y_true, y_pred_a, y_pred_b)
    return result.statistic, result.p_value
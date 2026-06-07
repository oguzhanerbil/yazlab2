"""
Çapraz doğrulama stratejileri.
- SKAB: dosya bazlı GroupKFold / StratifiedGroupKFold
- BATADAL: zaman sıralı %60/%20/%20 bölme
- Temporal validation ile veri sızıntısı önleme
- Detaylı raporlama ve validasyon
"""

import logging
import sys
from typing import Iterator, Tuple, List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold, 
    StratifiedGroupKFold, 
    TimeSeriesSplit,
    cross_val_score
)
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    f1_score,
    precision_recall_curve
)


class ValidationStrategy(Enum):
    """Validasyon stratejileri."""
    GROUP_KFOLD = "group_kfold"
    STRATIFIED_GROUP_KFOLD = "stratified_group_kfold"
    TEMPORAL_SPLIT = "temporal_split"
    TIME_SERIES = "time_series"


@dataclass
class SplitMetrics:
    """Bir fold için metrikler."""
    fold_id: int
    n_train: int
    n_val: int
    train_positive_ratio: float
    val_positive_ratio: float
    class_balance_train: Optional[Dict[int, int]] = None
    class_balance_val: Optional[Dict[int, int]] = None
    data_leakage_risk: float = 0.0  # 0-1 arası risk skoru
    
    def __repr__(self) -> str:
        return (
            f"SplitMetrics(fold={self.fold_id}, "
            f"train={self.n_train}, val={self.n_val}, "
            f"train_pos={self.train_positive_ratio:.2%}, "
            f"val_pos={self.val_positive_ratio:.2%})"
        )


@dataclass
class CrossValidationReport:
    """Çapraz doğrulama raporu."""
    strategy: str
    n_splits: int
    total_samples: int
    split_metrics: List[SplitMetrics]
    mean_train_size: float
    mean_val_size: float
    class_balance_ok: bool
    warnings: List[str]
    
    def __repr__(self) -> str:
        return (
            f"CrossValidationReport(\n"
            f"  strategy={self.strategy},\n"
            f"  n_splits={self.n_splits},\n"
            f"  total_samples={self.total_samples},\n"
            f"  mean_train_size={self.mean_train_size:.0f},\n"
            f"  mean_val_size={self.mean_val_size:.0f},\n"
            f"  class_balance_ok={self.class_balance_ok},\n"
            f"  warnings={len(self.warnings)}\n"
            f")"
        )


class CrossValidationError(Exception):
    """Çapraz doğrulama hatası."""
    pass


class CrossValidator:
    """Çapraz doğrulama yöneticisi."""
    
    def __init__(self, random_state: int = 42):
        self._random_state = random_state
        self._logger = self._setup_logger()
        self._report: Optional[CrossValidationReport] = None
    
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
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[pd.Series] = None
    ) -> None:
        """Giriş verilerini doğrula."""
        if X.shape[0] != len(y):
            raise CrossValidationError(
                f"X ve y boyutları uyuşmuyor: {X.shape[0]} vs {len(y)}"
            )
        
        if X.shape[0] < 10:
            self._logger.warning(
                f"Çok az örnek: {X.shape[0]}. Çapraz doğrulama güvenilir olmayabilir."
            )
        
        if groups is not None and len(groups) != X.shape[0]:
            raise CrossValidationError(
                f"groups boyutu uyuşmuyor: {len(groups)} vs {X.shape[0]}"
            )
        
        # Sınıf dengesini kontrol et
        unique, counts = np.unique(y, return_counts=True)
        min_class_count = counts.min()
        
        if min_class_count < 5:
            self._logger.warning(
                f"Az temsil edilen sınıf: {min_class_count} örnek"
            )
    
    def _calculate_split_metrics(
        self,
        y_train: np.ndarray,
        y_val: np.ndarray,
        fold_id: int
    ) -> SplitMetrics:
        """Fold metriklerini hesapla."""
        n_train, n_val = len(y_train), len(y_val)
        
        # Pozitif oranlarını hesapla (binary sınıf varsayılıyor)
        train_pos_ratio = (y_train == 1).sum() / n_train if n_train > 0 else 0
        val_pos_ratio = (y_val == 1).sum() / n_val if n_val > 0 else 0
        
        # Sınıf dengesi
        train_classes = {c: (y_train == c).sum() for c in np.unique(y_train)}
        val_classes = {c: (y_val == c).sum() for c in np.unique(y_val)}
        
        # Veri sızıntısı riski (oranlar arasındaki fark)
        leakage_risk = abs(train_pos_ratio - val_pos_ratio)
        
        return SplitMetrics(
            fold_id=fold_id,
            n_train=n_train,
            n_val=n_val,
            train_positive_ratio=train_pos_ratio,
            val_positive_ratio=val_pos_ratio,
            class_balance_train=train_classes,
            class_balance_val=val_classes,
            data_leakage_risk=leakage_risk
        )
    
    def skab_kfold_splits(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: pd.Series,
        n_splits: int = 5,
        stratified: bool = True,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, SplitMetrics]]:
        """
        SKAB için dosya bazlı GroupKFold / StratifiedGroupKFold.
        Aynı CSV dosyasına ait kayıtlar aynı fold'da kalır.
        
        Yields:
            (train_indices, val_indices, metrics)
        """
        self._validate_inputs(X, y, groups)
        
        self._logger.info(
            f"SKAB KFold başlanıyor: "
            f"n_splits={n_splits}, stratified={stratified}"
        )
        
        groups_arr = groups.values
        unique_groups = np.unique(groups_arr)
        self._logger.info(f"Benzersiz grup sayısı: {len(unique_groups)}")
        
        if len(unique_groups) < n_splits:
            self._logger.warning(
                f"Grup sayısı ({len(unique_groups)}) < n_splits ({n_splits}). "
                f"n_splits otomatik olarak {len(unique_groups)} ayarlandı."
            )
            n_splits = len(unique_groups)
        
        try:
            if stratified:
                kfold = StratifiedGroupKFold(
                    n_splits=n_splits,
                    shuffle=False,
                    random_state=self._random_state
                )
                splits = kfold.split(X, y, groups_arr)
            else:
                kfold = GroupKFold(n_splits=n_splits)
                splits = kfold.split(X, y, groups_arr)
            
            split_metrics_list = []
            
            for fold_id, (train_idx, val_idx) in enumerate(splits):
                y_train, y_val = y[train_idx], y[val_idx]
                
                metrics = self._calculate_split_metrics(y_train, y_val, fold_id)
                split_metrics_list.append(metrics)
                
                self._logger.debug(f"Fold {fold_id}: {metrics}")
                
                yield train_idx, val_idx, metrics
            
            # Rapor oluştur
            self._create_cv_report(
                strategy="SKAB (GroupKFold)",
                n_splits=n_splits,
                total_samples=X.shape[0],
                split_metrics_list=split_metrics_list
            )
        
        except Exception as e:
            self._logger.error(f"SKAB KFold hatası: {e}", exc_info=True)
            raise CrossValidationError(f"SKAB KFold başarısız: {e}") from e

    def batadal_temporal_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.60,
        val_ratio: float = 0.20,
        stratified: bool = False,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Dict[str, Any]
    ]:
        """
        BATADAL için zaman sıralı bölme.
        Veri sızıntısı önlenir (zaman boyutu korunur).
        
        Returns:
            ((X_train, y_train), (X_val, y_val), (X_test, y_test), metadata)
        """
        self._validate_inputs(X, y)
        
        # Oranlar doğrulaması
        if not (0 < train_ratio < 1 and 0 < val_ratio < 1):
            raise CrossValidationError(
                f"Oranlar 0-1 arası olmalı: train={train_ratio}, val={val_ratio}"
            )
        
        if train_ratio + val_ratio >= 1.0:
            raise CrossValidationError(
                f"train_ratio + val_ratio < 1 olmalı: {train_ratio + val_ratio}"
            )
        
        self._logger.info(
            f"BATADAL temporal split: "
            f"train={train_ratio:.0%}, val={val_ratio:.0%}, "
            f"test={1-train_ratio-val_ratio:.0%}"
        )
        
        n = len(X)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        self._logger.info(
            f"Bölme indisleri: train_end={train_end}, val_end={val_end}, n={n}"
        )
        
        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]
        
        # Metrikler
        train_metrics = self._calculate_split_metrics(y_train, y_val, fold_id=0)
        
        metadata = {
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
            "train_ratio": len(X_train) / n,
            "val_ratio": len(X_val) / n,
            "test_ratio": len(X_test) / n,
            "metrics": train_metrics
        }
        
        self._logger.info(
            f"Bölme tamamlandı: "
            f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
        )
        
        return (
            (X_train, y_train), 
            (X_val, y_val), 
            (X_test, y_test),
            metadata
        )

    def time_series_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, SplitMetrics]]:
        """
        Zaman serisi için TimeSeriesSplit.
        Eğitim seti zaman içinde genişler, test seti ileriye doğru ilerler.
        
        Yields:
            (train_indices, val_indices, metrics)
        """
        self._validate_inputs(X, y)
        
        self._logger.info(f"Time Series Split başlanıyor: n_splits={n_splits}")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        split_metrics_list = []
        
        try:
            for fold_id, (train_idx, val_idx) in enumerate(tscv.split(X)):
                y_train, y_val = y[train_idx], y[val_idx]
                
                metrics = self._calculate_split_metrics(y_train, y_val, fold_id)
                split_metrics_list.append(metrics)
                
                self._logger.debug(f"Fold {fold_id}: {metrics}")
                
                yield train_idx, val_idx, metrics
            
            # Rapor
            self._create_cv_report(
                strategy="Time Series Split",
                n_splits=n_splits,
                total_samples=X.shape[0],
                split_metrics_list=split_metrics_list
            )
        
        except Exception as e:
            self._logger.error(f"Time Series Split hatası: {e}", exc_info=True)
            raise CrossValidationError(f"Time Series Split başarısız: {e}") from e

    def _create_cv_report(
        self,
        strategy: str,
        n_splits: int,
        total_samples: int,
        split_metrics_list: List[SplitMetrics]
    ) -> None:
        """Çapraz doğrulama raporu oluştur."""
        train_sizes = [m.n_train for m in split_metrics_list]
        val_sizes = [m.n_val for m in split_metrics_list]
        
        mean_train_size = np.mean(train_sizes)
        mean_val_size = np.mean(val_sizes)
        
        # Sınıf dengesi kontrolü
        leakage_risks = [m.data_leakage_risk for m in split_metrics_list]
        mean_leakage_risk = np.mean(leakage_risks)
        class_balance_ok = mean_leakage_risk < 0.1  # %10 tolerans
        
        warnings = []
        if mean_leakage_risk > 0.2:
            warnings.append(
                f"Sınıf dengesi sorunu: ortalama risk={mean_leakage_risk:.2%}"
            )
        
        if min(train_sizes) < 10:
            warnings.append("Bazı train setleri çok küçük (<10 örnek)")
        
        self._report = CrossValidationReport(
            strategy=strategy,
            n_splits=n_splits,
            total_samples=total_samples,
            split_metrics=split_metrics_list,
            mean_train_size=mean_train_size,
            mean_val_size=mean_val_size,
            class_balance_ok=class_balance_ok,
            warnings=warnings
        )
        
        self._logger.info(f"CV Raporu: {self._report}")
    
    def get_report(self) -> Optional[CrossValidationReport]:
        """Raporu döndür."""
        return self._report


def skab_kfold_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    n_splits: int = 5,
    stratified: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    (Eski API için uyumluluk)
    SKAB için dosya bazlı GroupKFold / StratifiedGroupKFold.
    """
    validator = CrossValidator()
    for train_idx, val_idx, _ in validator.skab_kfold_splits(
        X, y, groups, n_splits, stratified
    ):
        yield train_idx, val_idx


def batadal_temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """
    (Eski API için uyumluluk)
    BATADAL için zaman sıralı bölme.
    """
    validator = CrossValidator()
    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = (
        validator.batadal_temporal_split(X, y, train_ratio, val_ratio)
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
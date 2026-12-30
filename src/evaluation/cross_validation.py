"""
Veri setine uygun bölme stratejileri.
- SKAB   : dosya (source_file) bazlı StratifiedGroupKFold; aynı CSV hiçbir zaman hem
           train hem test'te bulunmaz. İç doğrulama da dosya bazlıdır.
- BATADAL: zaman sıralı %60 train / %20 doğrulama / %20 test (rastgele bölme yok).
"""

from typing import Iterator, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def skab_kfold_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Dosya bazlı StratifiedGroupKFold. seed fold atamasını belirler (5 seed -> 5 farklı bölme)."""
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    n_splits = min(n_splits, n_groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in sgkf.split(X, np.asarray(y), groups):
        assert not set(groups[train_idx]) & set(groups[test_idx]), "Grup sızıntısı!"
        yield train_idx, test_idx


def inner_group_validation_split(
    train_idx: np.ndarray, groups: np.ndarray, val_ratio: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Train indekslerinden dosya bazlı iç doğrulama ayırır (early stopping + eşik seçimi)."""
    groups = np.asarray(groups)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    inner_tr, inner_val = next(gss.split(train_idx, groups=groups[train_idx]))
    return np.sort(train_idx[inner_tr]), np.sort(train_idx[inner_val])


def batadal_temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
):
    """Zaman sıralı bölme: ((X_tr, y_tr), (X_val, y_val), (X_te, y_te))."""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("Geçersiz oranlar.")
    n = len(X)
    a = int(n * train_ratio)
    b = a + int(n * val_ratio)
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])

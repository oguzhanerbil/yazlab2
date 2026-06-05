"""
Çapraz doğrulama stratejileri.
SKAB: dosya bazlı GroupKFold / StratifiedGroupKFold.
BATADAL: zaman sıralı %60/%20/%20 bölme.
"""

import numpy as np
import pandas as pd
from typing import Iterator, Tuple, List
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def skab_kfold_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    n_splits: int = 5,
    stratified: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    SKAB için dosya bazlı GroupKFold / StratifiedGroupKFold.
    Aynı CSV dosyasına ait kayıtlar aynı fold'da kalır.
    """
    groups_arr = groups.values
    if stratified:
        kfold = StratifiedGroupKFold(n_splits=n_splits)
        splits = kfold.split(X, y, groups_arr)
    else:
        kfold = GroupKFold(n_splits=n_splits)
        splits = kfold.split(X, y, groups_arr)
    return splits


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
    BATADAL için zaman sıralı bölme.
    Satır bazlı rastgele bölme YAPILMAZ.
    Returns: ((X_train, y_train), (X_val, y_val), (X_test, y_test))
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

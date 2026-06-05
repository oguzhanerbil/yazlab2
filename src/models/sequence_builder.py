"""
Zaman serisi verilerini sliding window ile derin öğrenme sekanslarına dönüştürür.
"""

import numpy as np
from typing import Tuple


def build_sequences(
    X: np.ndarray, y: np.ndarray, seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    (N, features) formatındaki veriyi (N-seq_len, seq_len, features) formatına dönüştürür.
    Hedef: her sekansın son adımındaki etiket.
    """
    if len(X) <= seq_len:
        raise ValueError(
            f"Veri uzunluğu ({len(X)}) sekans uzunluğundan ({seq_len}) büyük olmalıdır."
        )
    X_seqs, y_seqs = [], []
    for i in range(seq_len, len(X)):
        X_seqs.append(X[i - seq_len: i])
        y_seqs.append(y[i])
    return np.array(X_seqs), np.array(y_seqs)

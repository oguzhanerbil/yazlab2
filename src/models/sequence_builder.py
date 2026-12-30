"""
Zaman serisini derin öğrenme sekanslarına dönüştürür.

Satır t için sekans: [t - L + 1, ..., t] (şimdiki adım DAHİL), etiket: y[t].
Sekanslar segment (SKAB'da dosya) sınırlarını aşmaz; segmentin ilk L-1 satırı
için eksik geçmiş, segmentin ilk satırı tekrarlanarak doldurulur (edge padding).
Böylece her satır için tam bir tahmin üretilir ve tüm modeller aynı satırlarda
karşılaştırılabilir (McNemar için gerekli).
"""

from typing import Optional, Tuple

import numpy as np


def build_sequences(
    X: np.ndarray, y: Optional[np.ndarray], seq_len: int, segment_ids: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    n = len(X)
    if n == 0:
        raise ValueError("Boş veri.")
    if segment_ids is None:
        segment_ids = np.zeros(n, dtype=int)
    segment_ids = np.asarray(segment_ids)

    # her satırın kendi segmentindeki başlangıç indeksi
    starts = np.zeros(n, dtype=int)
    change = np.ones(n, dtype=bool)
    change[1:] = segment_ids[1:] != segment_ids[:-1]
    start_positions = np.where(change)[0]
    seg_index = np.cumsum(change) - 1
    starts = start_positions[seg_index]

    offsets = np.arange(-seq_len + 1, 1)                     # (-L+1 .. 0)
    idx = np.arange(n)[:, None] + offsets[None, :]           # (n, L)
    idx = np.maximum(idx, starts[:, None])                   # segment başında edge padding
    X_seq = X[idx]
    y_seq = None if y is None else np.asarray(y)
    return X_seq, y_seq

"""
PAA – Piecewise Aggregate Approximation
Zaman serisini eşit uzunlukta segmentlere bölerek her segmentin ortalamasını alır.
"""

import numpy as np
from typing import Union


class PAA:
    """Piecewise Aggregate Approximation dönüştürücüsü."""

    def __init__(self, segments: int):
        if segments < 1:
            raise ValueError("segments >= 1 olmalıdır.")
        self._segments = segments

    @property
    def segments(self) -> int:
        return self._segments

    def transform(self, series: np.ndarray) -> np.ndarray:
        """
        1-D zaman serisini PAA temsiline dönüştürür.
        Uzunluk segments'e bölünemeyen dizilerde son segment uyarlanır.
        """
        n = len(series)
        if n < self._segments:
            raise ValueError(
                f"Dizi uzunluğu ({n}) segment sayısından ({self._segments}) küçük olamaz."
            )
        segment_len = n / self._segments
        paa = np.zeros(self._segments)
        for i in range(self._segments):
            start = int(np.floor(i * segment_len))
            end = int(np.floor((i + 1) * segment_len))
            end = min(end, n)
            paa[i] = series[start:end].mean()
        return paa

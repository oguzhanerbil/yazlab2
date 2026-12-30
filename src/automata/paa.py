"""
PAA – Piecewise Aggregate Approximation (Keogh ve ark., 2001)
Zaman serisini eşit uzunlukta parçalara bölüp her parçanın ortalamasını alır.
"""

import numpy as np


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
        1-D seriyi `segments` adet parça ortalamasına indirger.
        Uzunluk segments'e tam bölünmüyorsa parça sınırları kesirli hesaplanır.
        """
        series = np.asarray(series, dtype=float)
        n = len(series)
        if n < self._segments:
            raise ValueError(
                f"Dizi uzunluğu ({n}) segment sayısından ({self._segments}) küçük olamaz."
            )
        bounds = np.floor(np.arange(self._segments + 1) * n / self._segments).astype(int)
        return np.array([series[bounds[i]:bounds[i + 1]].mean() for i in range(self._segments)])

    @staticmethod
    def transform_by_frame(series: np.ndarray, frame_size: int) -> np.ndarray:
        """
        Seriyi `frame_size` uzunluklu ardışık çerçevelere böler ve her çerçevenin
        ortalamasını döner (son çerçeve kısa olabilir). Çıktı uzunluğu ceil(n / frame_size).
        Çerçeve k, ham indekslerde [k*frame_size, (k+1)*frame_size) aralığını temsil eder.
        """
        if frame_size < 1:
            raise ValueError("frame_size >= 1 olmalıdır.")
        series = np.asarray(series, dtype=float)
        n = len(series)
        if n == 0:
            return np.array([])
        n_full = n // frame_size
        means = series[:n_full * frame_size].reshape(n_full, frame_size).mean(axis=1)
        if n_full * frame_size < n:
            means = np.append(means, series[n_full * frame_size:].mean())
        return means

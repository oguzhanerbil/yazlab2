"""
SAX – Symbolic Aggregate approXimation
PAA çıktısını sembolik harflere dönüştürür.
Gaussian kesim noktaları (breakpoints) kullanılır.
"""

import numpy as np
from scipy.stats import norm
from typing import List


class SAX:
    """SAX sembolik temsil dönüştürücüsü."""

    # a-z aralığındaki harfler yeterli
    _ALPHABET = "abcdefghijklmnopqrstuvwxyz"

    def __init__(self, alphabet_size: int):
        if alphabet_size < 2 or alphabet_size > len(self._ALPHABET):
            raise ValueError(f"alphabet_size [2, {len(self._ALPHABET)}] aralığında olmalıdır.")
        self._alphabet_size = alphabet_size
        self._breakpoints = self._compute_breakpoints(alphabet_size)

    @staticmethod
    def _compute_breakpoints(a: int) -> np.ndarray:
        """Gaussian dağılımına göre kesim noktalarını hesaplar."""
        quantiles = np.linspace(0, 1, a + 1)[1:-1]  # uç değerler hariç
        return norm.ppf(quantiles)

    @property
    def alphabet_size(self) -> int:
        return self._alphabet_size

    def transform(self, paa_values: np.ndarray) -> str:
        """PAA değerlerini SAX string'ine dönüştürür."""
        result = []
        for val in paa_values:
            idx = np.searchsorted(self._breakpoints, val, side="right")
            result.append(self._ALPHABET[idx])
        return "".join(result)

    def get_symbol(self, value: float) -> str:
        """Tek bir değeri SAX harfine dönüştürür."""
        idx = np.searchsorted(self._breakpoints, value, side="right")
        return self._ALPHABET[idx]

"""
SAX – Symbolic Aggregate approXimation (Lin, Keogh ve ark., 2003/2007)
Z-normalize PAA değerlerini N(0,1) altında eşit olasılıklı bölgelere ayıran
kesim noktalarıyla harflere dönüştürür.
"""

import numpy as np
from scipy.stats import norm


class SAX:
    """SAX sembolik temsil dönüştürücüsü."""

    _ALPHABET = "abcdefghijklmnopqrstuvwxyz"

    def __init__(self, alphabet_size: int):
        if alphabet_size < 2 or alphabet_size > len(self._ALPHABET):
            raise ValueError(f"alphabet_size [2, {len(self._ALPHABET)}] aralığında olmalıdır.")
        self._alphabet_size = alphabet_size
        self._breakpoints = self._compute_breakpoints(alphabet_size)

    @staticmethod
    def _compute_breakpoints(a: int) -> np.ndarray:
        """beta_i = Phi^-1(i / a), i = 1..a-1"""
        return norm.ppf(np.linspace(0, 1, a + 1)[1:-1])

    @property
    def alphabet_size(self) -> int:
        return self._alphabet_size

    @property
    def breakpoints(self) -> np.ndarray:
        return self._breakpoints.copy()

    def transform(self, paa_values: np.ndarray) -> str:
        """PAA değerlerini SAX string'ine dönüştürür."""
        idx = np.searchsorted(self._breakpoints, np.asarray(paa_values, dtype=float), side="right")
        return "".join(self._ALPHABET[i] for i in np.atleast_1d(idx))

    def get_symbol(self, value: float) -> str:
        """Tek bir değeri SAX harfine dönüştürür."""
        return self._ALPHABET[int(np.searchsorted(self._breakpoints, value, side="right"))]

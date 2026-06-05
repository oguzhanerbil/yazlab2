"""
Model arayüzü (abstract base class).
Tüm derin öğrenme modelleri bu arayüzü uygular.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Optional, Tuple


class BaseModel(ABC):
    """Tüm modellerin uyması gereken arayüz."""

    @abstractmethod
    def build(self, input_shape: Tuple[int, ...], **kwargs) -> None:
        """Modeli inşa eder."""

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> dict:
        """Modeli eğitir. Eğitim geçmişini (history) döner."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Tahmin üretir (0/1 dizisi)."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Olasılık tahminleri üretir."""

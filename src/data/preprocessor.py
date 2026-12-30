"""
Veri ön işleme pipeline'ı.

- Eksik/sentinel değerler: ileri doldurma + TRAIN medyanı
- Normalizasyon: StandardScaler (veya MinMax) yalnızca train üzerinde fit
- PCA: yalnızca train üzerinde fit; ilk bileşen (PC1) otomata için kullanılır
- PC1, train istatistikleriyle z-normalize edilir (SAX N(0,1) kesim noktaları varsayar)

Derin öğrenme modelleri tüm standartlaştırılmış özellikleri (çok değişkenli) kullanır;
PCA ile tek boyuta indirgeme yalnızca tek boyutlu çalışan otomata içindir.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from configs import PreprocessingConfig


class Preprocessor:
    """Train'de fit, val/test'e aynı dönüşüm (veri sızıntısı yok)."""

    def __init__(self, cfg: PreprocessingConfig):
        self._cfg = cfg
        kind = cfg.scaler_type.lower()
        self._scaler = StandardScaler() if kind == "standard" else (
            MinMaxScaler() if kind == "minmax" else StandardScaler(with_mean=False, with_std=False))
        self._pca: Optional[PCA] = None
        self._pc1_mean: float = 0.0
        self._pc1_std: float = 1.0
        self._feature_cols: Optional[List[str]] = None
        self._medians: Optional[pd.Series] = None
        self._fitted = False

    # ------------------------------------------------------------------ #
    def _clean(self, X: pd.DataFrame) -> pd.DataFrame:
        X_num = X.apply(pd.to_numeric, errors="coerce").astype(np.float64)
        X_num = X_num.replace(list(self._cfg.missing_sentinels) + [np.inf, -np.inf], np.nan)
        return X_num.ffill()

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        X_num = self._clean(X)
        self._medians = X_num.median()
        X_num = X_num.fillna(self._medians).fillna(0.0)
        stds = X_num.std(axis=0)
        self._feature_cols = [c for c in X_num.columns if stds[c] > self._cfg.min_feature_std]
        if not self._feature_cols:
            raise RuntimeError("Train verisinde varyansı olan hiç özellik yok.")
        X_scaled = self._scaler.fit_transform(X_num[self._feature_cols].values)

        if self._cfg.pca_n_components and X_scaled.shape[1] > 1:
            self._pca = PCA(n_components=self._cfg.pca_n_components, svd_solver="full")
            pcs = self._pca.fit_transform(X_scaled)
            pc1 = pcs[:, 0]
        else:
            pc1 = X_scaled[:, 0]
        self._pc1_mean = float(pc1.mean())
        self._pc1_std = float(pc1.std()) or 1.0
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Standartlaştırılmış çok değişkenli özellik matrisi (n, d)."""
        if not self._fitted:
            raise RuntimeError("Preprocessor henüz fit edilmedi.")
        X_num = self._clean(X)
        for c in self._feature_cols:
            if c not in X_num.columns:
                X_num[c] = np.nan
        X_num = X_num[self._feature_cols].fillna(self._medians[self._feature_cols]).fillna(0.0)
        return self._scaler.transform(X_num.values)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_pc1(self, X_scaled: np.ndarray) -> np.ndarray:
        """Standartlaştırılmış matristen z-normalize PC1 serisi (n,)."""
        if not self._fitted:
            raise RuntimeError("Preprocessor henüz fit edilmedi.")
        pc1 = self._pca.transform(X_scaled)[:, 0] if self._pca is not None else X_scaled[:, 0]
        return (pc1 - self._pc1_mean) / self._pc1_std

    @property
    def n_features(self) -> int:
        return len(self._feature_cols or [])

    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_cols or [])

    def explained_variance_ratio(self) -> Optional[np.ndarray]:
        return self._pca.explained_variance_ratio_ if self._pca is not None else None


def add_gaussian_noise(X: np.ndarray, std: float, seed: int = 42) -> np.ndarray:
    """Standartlaştırılmış uzayda N(0, std^2) gürültü ekler (deterministik)."""
    if std <= 0:
        return X.copy()
    rng = np.random.default_rng(seed)
    return X + rng.normal(0.0, std, size=X.shape)

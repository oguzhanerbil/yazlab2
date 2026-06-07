"""
Veri ön işleme pipeline'ı.
Normalizasyon ve PCA sadece train verisi üzerinde fit edilir.
Veri sızıntısı (data leakage) önlenir.
"""
import logging
import sys
from contextlib import nullcontext
from typing import Tuple, Optional, List, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from threadpoolctl import threadpool_limits

from configs import PreprocessingConfig


class Preprocessor:
    """
    Normalizasyon + PCA pipeline'ı.
    Fit yalnızca train verisinde yapılır; transform her bölüme ayrı uygulanır.
    """

    def __init__(self, cfg: PreprocessingConfig):
        self._cfg = cfg
        self._scaler = self._build_scaler()
        self._pca: Optional[PCA] = None
        self._fitted = False
        self._feature_cols: Optional[List[str]] = None
        self._logger = logging.getLogger(__name__)

    def _build_scaler(self):
        scaler_name = getattr(self._cfg, "scaler", getattr(self._cfg, "scaler_type", "minmax"))
        scaler_name = (scaler_name or "minmax").lower()
        if scaler_name in ("standard", "std", "standardscaler"):
            return StandardScaler()
        return MinMaxScaler()

    def _clean_numeric(self, df: pd.DataFrame, for_fit: bool = False) -> pd.DataFrame:
        X_num = df.apply(pd.to_numeric, errors="coerce").select_dtypes(include=[np.number]).copy()

        X_num.replace([-999, -999.0, -9999, -9999.0], np.nan, inplace=True)
        X_num.replace([np.inf, -np.inf], np.nan, inplace=True)

        X_num.ffill(inplace=True)
        X_num.bfill(inplace=True)
        X_num = X_num.fillna(X_num.median()).fillna(0.0)

        nunique = X_num.nunique(dropna=False)
        keep_cols = nunique[nunique > 1].index.tolist()
        X_num = X_num[keep_cols]

        if for_fit:
            self._feature_cols = list(X_num.columns)

        return X_num

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        X_num = self._clean_numeric(X, for_fit=True)
        if X_num.shape[1] == 0:
            raise RuntimeError("Hiç sayısal özellik kalmadı.")

        X_arr = X_num.values.astype(np.float64)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)

        stds = X_arr.std(axis=0)
        keep_mask = stds > 1e-4
        if not keep_mask.all():
            X_arr = X_arr[:, keep_mask]
            if self._feature_cols is not None:
                self._feature_cols = [c for i, c in enumerate(self._feature_cols) if keep_mask[i]]
            if X_arr.shape[1] == 0:
                raise RuntimeError("Tüm sütunlar düşük varyans nedeniyle çıkarıldı.")

        X_scaled = self._scaler.fit_transform(X_arr)

        # --- 32-BIT ZIRHI (APPLE SILICON DEADLOCK BYPASS) ---
        X_scaled_32 = X_scaled.astype(np.float32)
        X_out = X_scaled_32

        pca_cfg = getattr(self._cfg, "pca_n_components", 0)
        if X_scaled.shape[1] > 1 and pca_cfg not in (0, None):
            try:
                # Karışık tipleri güvenli hale getir
                n_features = X_scaled_32.shape[1]
                if isinstance(pca_cfg, int):
                    n_components = min(max(1, int(pca_cfg)), n_features)
                else:
                    # float (ör. 0.95) veya 'mle' vb. scikit-learn'in desteklediği değerler
                    n_components = pca_cfg

                limit_ctx = threadpool_limits(limits=1, user_api='blas') if sys.platform == 'darwin' else nullcontext()
                with limit_ctx:
                    self._pca = PCA(n_components=n_components, svd_solver='full')
                    X_out = self._pca.fit_transform(X_scaled_32)

                    if not np.isfinite(self._pca.components_).all():
                        self._logger.warning("PCA bileşenleri sonsuz/NaN içeriyor; PCA devre dışı bırakılıyor.")
                        self._pca = None
                        X_out = X_scaled_32
            except Exception as e:
                self._logger.warning("PCA fit hatası; PCA atlandı: %s", e, exc_info=True)
                self._pca = None
                X_out = X_scaled_32

        self._fitted = True
        return X_out.astype(np.float64)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Preprocessor henüz fit edilmedi.")

        if not self._feature_cols:
            raise RuntimeError("Özellik listesi yok; fit işlemi başarılı olmamış olabilir.")

        X_subset = pd.DataFrame(index=X.index)
        for c in self._feature_cols:
            if c in X.columns:
                X_subset[c] = pd.to_numeric(X[c], errors="coerce")
            else:
                X_subset[c] = 0.0

        # Eksik, hatalı ve sonsuz verileri kesin olarak yok et
        X_subset.replace([-999, -999.0, -9999, -9999.0, np.inf, -np.inf], np.nan, inplace=True)
        X_subset.ffill(inplace=True)
        X_subset.bfill(inplace=True)
        X_subset = X_subset.fillna(X_subset.median()).fillna(0.0)

        X_arr = X_subset.values.astype(np.float64)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)

        # Scaler ile dönüştür
        X_scaled = self._scaler.transform(X_arr)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=1.0, neginf=0.0)
        X_scaled = np.clip(X_scaled, -1.0, 2.0)

        # --- NÜKLEER ÇÖZÜM: Scikit-Learn PCA Bypassi ---
        if self._pca is not None:
            try:
                # 1. Adım: Veriyi PCA ortalamasından çıkar (dtype uyumluluğu için float32)
                X_centered = X_scaled.astype(np.float32) - self._pca.mean_.astype(np.float32)

                # Aşırı küçük sayıları yuvarla (subnormal sorunları azaltma)
                X_centered = np.round(X_centered, decimals=5)

                # 2. Adım: Manuel Matris Çarpımı (Apple BLAS kütüphanesini atlatmak için einsum kullanıyoruz)
                X_proj = np.einsum('ij,kj->ik', X_centered, self._pca.components_.astype(np.float32), optimize=False)

                return np.nan_to_num(X_proj, nan=0.0)
            except Exception as e:
                self._logger.warning("Manuel PCA Bypass Hatası: %s", e, exc_info=True)
                return X_scaled
        else:
            return X_scaled

    def explained_variance_ratio(self) -> Optional[np.ndarray]:
        if self._pca is not None:
            return self._pca.explained_variance_ratio_
        return None


def add_gaussian_noise(X: np.ndarray, std: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, std, size=X.shape)
    return X + noise

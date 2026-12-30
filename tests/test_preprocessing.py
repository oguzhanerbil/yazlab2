"""
Birim Testler – Veri Ön İşleme ve Leakage Kontrolü.
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessor import Preprocessor, add_gaussian_noise
from configs import PreprocessingConfig


class TestPreprocessor(unittest.TestCase):

    def _make_cfg(self, n_components=1, scaler="standard") -> PreprocessingConfig:
        cfg = PreprocessingConfig()
        cfg.pca_n_components = n_components
        cfg.scaler_type = scaler
        return cfg

    def _make_df(self, n=100, features=5) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return pd.DataFrame(rng.standard_normal((n, features)), columns=[f"f{i}" for i in range(features)])

    def test_fit_transform_shape(self):
        """Çok değişkenli (DL) çıktı tüm özellikleri, to_pc1 tek boyutu verir."""
        cfg = self._make_cfg(n_components=1)
        prep = Preprocessor(cfg)
        X = self._make_df()
        result = prep.fit_transform(X)
        self.assertEqual(result.shape, (100, 5))
        self.assertEqual(prep.to_pc1(result).shape, (100,))

    def test_pc1_is_z_normalized_on_train(self):
        """SAX N(0,1) varsayar: PC1 train üzerinde ortalama 0, std 1 olmalı."""
        prep = Preprocessor(self._make_cfg())
        X = self._make_df(n=500) * 7.0
        z = prep.to_pc1(prep.fit_transform(X))
        self.assertAlmostEqual(float(z.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(z.std()), 1.0, places=6)

    def test_no_clipping_of_extremes(self):
        """Anomali genelde uç değerdir; transform değerleri kırpmamalı."""
        prep = Preprocessor(self._make_cfg())
        prep.fit(self._make_df(n=200))
        extreme = pd.DataFrame(np.full((1, 5), 50.0), columns=[f"f{i}" for i in range(5)])
        self.assertGreater(float(prep.transform(extreme).max()), 10.0)

    def test_missing_filled_with_train_median(self):
        prep = Preprocessor(self._make_cfg())
        X = self._make_df(n=200)
        prep.fit(X)
        X_te = pd.DataFrame([[np.nan] * 5], columns=X.columns)
        expected = prep.transform(pd.DataFrame([X.median().values], columns=X.columns))
        np.testing.assert_allclose(prep.transform(X_te), expected)

    def test_transform_without_fit_raises(self):
        cfg = self._make_cfg()
        prep = Preprocessor(cfg)
        with self.assertRaises(RuntimeError):
            prep.transform(self._make_df())

    def test_no_leakage_between_sets(self):
        """Transform yalnızca fit edilen scaler ile çalışmalı."""
        cfg = self._make_cfg()
        prep = Preprocessor(cfg)
        X_train = self._make_df(n=80)
        X_test = self._make_df(n=20)
        prep.fit_transform(X_train)
        result = prep.transform(X_test)
        self.assertEqual(result.shape[0], 20)

    def test_single_feature_no_pca(self):
        cfg = self._make_cfg(n_components=1)
        prep = Preprocessor(cfg)
        X = pd.DataFrame(np.random.randn(50, 1), columns=["x"])
        result = prep.fit_transform(X)
        self.assertEqual(result.shape, (50, 1))
        self.assertEqual(prep.to_pc1(result).shape, (50,))

    def test_minmax_scaler(self):
        cfg = self._make_cfg(scaler="minmax")
        prep = Preprocessor(cfg)
        X = pd.DataFrame(np.random.randn(50, 3))
        result = prep.fit_transform(X)
        self.assertEqual(result.shape[0], 50)


class TestGaussianNoise(unittest.TestCase):

    def test_shape_preserved(self):
        X = np.random.randn(100, 5)
        noisy = add_gaussian_noise(X, std=0.1)
        self.assertEqual(X.shape, noisy.shape)

    def test_noise_applied(self):
        X = np.zeros((100, 5))
        noisy = add_gaussian_noise(X, std=1.0, seed=42)
        self.assertFalse(np.allclose(X, noisy))

    def test_reproducibility(self):
        X = np.random.randn(50, 3)
        n1 = add_gaussian_noise(X, std=0.5, seed=7)
        n2 = add_gaussian_noise(X, std=0.5, seed=7)
        np.testing.assert_array_equal(n1, n2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Birim Testler – Metrikler ve istatistiksel testler."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import (aggregate_seed_results, compute_metrics, holm_correction,  # noqa: E402
                                    mcnemar_test, wilcoxon_test)
from src.models.sequence_builder import build_sequences  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        m = compute_metrics(y, y)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)

    def test_all_wrong(self):
        m = compute_metrics(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]))
        self.assertAlmostEqual(m["accuracy"], 0.0)
        self.assertAlmostEqual(m["f1"], 0.0)

    def test_f1_is_for_anomaly_class_not_weighted(self):
        """%95 normal veride hepsine 'normal' demek F1=0 vermeli (weighted F1 ~0.93 verirdi)."""
        y = np.array([0] * 95 + [1] * 5)
        m = compute_metrics(y, np.zeros(100, dtype=int))
        self.assertAlmostEqual(m["accuracy"], 0.95)
        self.assertAlmostEqual(m["recall"], 0.0)
        self.assertAlmostEqual(m["f1"], 0.0)

    def test_binary_values(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        p = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
        m = compute_metrics(y, p)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))

    def test_auc_when_scores_given(self):
        y = np.array([0, 0, 1, 1])
        m = compute_metrics(y, y, np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertAlmostEqual(m["roc_auc"], 1.0)

    def test_aggregate_seeds(self):
        agg = aggregate_seed_results([{"f1": 0.8}, {"f1": 0.7}, {"f1": 0.75}])
        self.assertAlmostEqual(agg["f1"]["mean"], 0.75)
        self.assertAlmostEqual(agg["f1"]["std"], np.std([0.8, 0.7, 0.75]))

    def test_wilcoxon_identical(self):
        self.assertEqual(wilcoxon_test([0.1, 0.2], [0.1, 0.2])[1], 1.0)

    def test_mcnemar_counts(self):
        y = np.array([1, 1, 0, 0, 1])
        r = mcnemar_test(y, np.array([1, 1, 0, 0, 0]), np.array([0, 1, 0, 1, 1]))
        self.assertEqual(r["a_correct_b_wrong"], 2)
        self.assertEqual(r["a_wrong_b_correct"], 1)

    def test_holm(self):
        np.testing.assert_allclose(holm_correction([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


class TestSequenceBuilder(unittest.TestCase):
    def test_includes_current_step(self):
        X = np.arange(10, dtype=float)[:, None]
        Xs, _ = build_sequences(X, None, 3)
        np.testing.assert_array_equal(Xs[5, :, 0], [3, 4, 5])   # satır 5'in sekansı 5'i içerir

    def test_one_sequence_per_row_with_edge_padding(self):
        X = np.arange(10, dtype=float)[:, None]
        Xs, _ = build_sequences(X, None, 4)
        self.assertEqual(len(Xs), 10)
        np.testing.assert_array_equal(Xs[0, :, 0], [0, 0, 0, 0])

    def test_no_cross_segment_sequences(self):
        X = np.arange(8, dtype=float)[:, None]
        seg = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        Xs, _ = build_sequences(X, None, 3, seg)
        np.testing.assert_array_equal(Xs[4, :, 0], [4, 4, 4])   # segment 1'in ilk satırı geçmişe bakmaz
        np.testing.assert_array_equal(Xs[5, :, 0], [4, 4, 5])


if __name__ == "__main__":
    unittest.main(verbosity=2)

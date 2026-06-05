"""
Birim Testler – Metrik Hesaplama.
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import compute_metrics, aggregate_seed_results


class TestMetrics(unittest.TestCase):

    def test_perfect_predictions(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        m = compute_metrics(y, y)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)

    def test_all_wrong(self):
        y = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        m = compute_metrics(y, y_pred)
        self.assertAlmostEqual(m["accuracy"], 0.0)

    def test_keys_present(self):
        y = np.array([0, 1, 0, 1])
        m = compute_metrics(y, y)
        for key in ["accuracy", "precision", "recall", "f1"]:
            self.assertIn(key, m)

    def test_aggregate_seeds(self):
        results = [
            {"f1": 0.8, "accuracy": 0.9},
            {"f1": 0.7, "accuracy": 0.85},
            {"f1": 0.75, "accuracy": 0.87},
        ]
        agg = aggregate_seed_results(results)
        self.assertIn("f1", agg)
        self.assertAlmostEqual(agg["f1"]["mean"], np.mean([0.8, 0.7, 0.75]), places=4)
        self.assertAlmostEqual(agg["f1"]["std"], np.std([0.8, 0.7, 0.75]), places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

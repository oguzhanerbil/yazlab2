"""
Birim Testler – Levenshtein ve Unseen Pattern Yönetimi.
Bu testler zorunludur (proje isterlerine göre).
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.automata.levenshtein import levenshtein_distance, find_nearest_pattern
from src.automata.paa import PAA
from src.automata.sax import SAX
from src.automata.probabilistic_automata import ProbabilisticAutomata
from configs import AutomataConfig


class TestLevenshtein(unittest.TestCase):
    """Levenshtein mesafe hesaplamalarını doğrular."""

    def test_identical_strings(self):
        self.assertEqual(levenshtein_distance("abc", "abc"), 0)

    def test_empty_strings(self):
        self.assertEqual(levenshtein_distance("", ""), 0)

    def test_one_empty(self):
        self.assertEqual(levenshtein_distance("abc", ""), 3)
        self.assertEqual(levenshtein_distance("", "abc"), 3)

    def test_single_substitution(self):
        self.assertEqual(levenshtein_distance("abc", "axc"), 1)

    def test_single_insertion(self):
        self.assertEqual(levenshtein_distance("abc", "abcd"), 1)

    def test_single_deletion(self):
        self.assertEqual(levenshtein_distance("abcd", "abc"), 1)

    def test_completely_different(self):
        # "abc" → "xyz": 3 substitutions
        self.assertEqual(levenshtein_distance("abc", "xyz"), 3)

    def test_symmetry(self):
        a, b = "hello", "hallo"
        self.assertEqual(levenshtein_distance(a, b), levenshtein_distance(b, a))

    def test_example_from_spec(self):
        # Proje dokümantasyonundaki örnek
        # "adc" nearest to "abc" → distance 1
        self.assertEqual(levenshtein_distance("adc", "abc"), 1)


class TestFindNearestPattern(unittest.TestCase):
    """Unseen pattern'ların eşlenmesini doğrular."""

    def test_exact_match(self):
        known = ["abc", "bcd", "cde"]
        nearest, dist = find_nearest_pattern("abc", known)
        self.assertEqual(nearest, "abc")
        self.assertEqual(dist, 0)

    def test_nearest_is_correct(self):
        known = ["abc", "xyz", "aaa"]
        nearest, dist = find_nearest_pattern("adc", known)
        # "adc" vs "abc" = 1, "adc" vs "xyz" = 3, "adc" vs "aaa" = 2
        self.assertEqual(nearest, "abc")
        self.assertEqual(dist, 1)

    def test_empty_known_raises(self):
        with self.assertRaises(ValueError):
            find_nearest_pattern("abc", [])

    def test_spec_example(self):
        """Proje dökümantasyonundaki örnek: unseen='adc', nearest='abc', dist=1."""
        known = ["aab", "abc", "bcc"]
        nearest, dist = find_nearest_pattern("adc", known)
        self.assertEqual(nearest, "abc")
        self.assertEqual(dist, 1)


class TestPAA(unittest.TestCase):
    """PAA dönüşümünü doğrular."""

    def test_output_length(self):
        series = np.arange(12, dtype=float)
        paa = PAA(segments=3)
        result = paa.transform(series)
        self.assertEqual(len(result), 3)

    def test_segment_mean(self):
        series = np.array([1.0, 2.0, 3.0, 4.0])
        paa = PAA(segments=2)
        result = paa.transform(series)
        np.testing.assert_allclose(result[0], 1.5)
        np.testing.assert_allclose(result[1], 3.5)

    def test_too_short_raises(self):
        paa = PAA(segments=5)
        with self.assertRaises(ValueError):
            paa.transform(np.array([1.0, 2.0]))


class TestSAX(unittest.TestCase):
    """SAX sembolik dönüşümü doğrular."""

    def test_output_length(self):
        sax = SAX(alphabet_size=3)
        paa_vals = np.array([0.0, 1.0, -1.0])
        result = sax.transform(paa_vals)
        self.assertEqual(len(result), 3)

    def test_only_valid_letters(self):
        sax = SAX(alphabet_size=4)
        paa_vals = np.random.randn(10)
        result = sax.transform(paa_vals)
        valid = set("abcdefghijklmnopqrstuvwxyz")
        for ch in result:
            self.assertIn(ch, valid)

    def test_invalid_alphabet_size(self):
        with self.assertRaises(ValueError):
            SAX(alphabet_size=1)


class TestProbabilisticAutomata(unittest.TestCase):
    """Otomata modelinin temel işlevlerini doğrular."""

    def _make_cfg(self, window_size=4, alphabet_size=3, threshold=0.01) -> AutomataConfig:
        cfg = AutomataConfig()
        cfg.window_size = window_size
        cfg.alphabet_size = alphabet_size
        cfg.anomaly_threshold = threshold
        return cfg

    def test_fit_creates_states(self):
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        series = np.random.randn(200)
        automata.fit(series)
        self.assertGreater(automata.get_state_count(), 0)

    def test_predict_returns_correct_length(self):
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        series = np.random.randn(200)
        automata.fit(series)
        test_series = np.random.randn(100)
        predictions, explanations = automata.predict(test_series)
        self.assertGreater(len(predictions), 0)
        self.assertEqual(len(predictions), len(explanations))

    def test_predict_without_fit_raises(self):
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        with self.assertRaises(RuntimeError):
            automata.predict(np.random.randn(50))

    def test_explanation_structure(self):
        """Her açıklama gerekli alanları içermeli."""
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        automata.fit(np.random.randn(200))
        _, explanations = automata.predict(np.random.randn(80))
        required_keys = {
            "time_step", "state", "pattern", "status",
            "path_probability", "decision", "confidence_score"
        }
        for exp in explanations:
            self.assertTrue(required_keys.issubset(exp.keys()), f"Eksik alanlar: {required_keys - exp.keys()}")

    def test_unseen_pattern_handled_gracefully(self):
        """Görülmemiş pattern'lar hata vermemeli, Levenshtein ile eşlenmeli."""
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        # Küçük alfabe ile eğit
        train = np.ones(200)
        automata.fit(train)
        # Farklı test verisiyle çalıştır
        test = np.random.randn(100)
        predictions, explanations = automata.predict(test)
        # Unseen olanlar için mapped_to veya decision dolu olmalı
        self.assertIsNotNone(predictions)

    def test_transition_probabilities_sum_to_one(self):
        """Her durum için çıkış olasılıkları 1'e yakın toplanmalı."""
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        automata.fit(np.random.randn(400))
        trans = automata.get_transition_matrix()
        for src, targets in trans.items():
            total = sum(targets.values())
            self.assertAlmostEqual(total, 1.0, places=5, msg=f"Durum {src} için toplam={total}")

    def test_decision_is_binary(self):
        """Decision alanı yalnızca 'normal' veya 'anomaly' olabilir."""
        cfg = self._make_cfg()
        automata = ProbabilisticAutomata(cfg)
        automata.fit(np.random.randn(200))
        _, explanations = automata.predict(np.random.randn(80))
        for exp in explanations:
            self.assertIn(exp["decision"], {"normal", "anomaly"})

    def test_path_probability_calculation(self):
        """Çok adımlı path probability hesaplamasını doğrular."""
        cfg = self._make_cfg()
        cfg.path_length = 2
        automata = ProbabilisticAutomata(cfg)
        automata.fit(np.random.randn(200))
        _, explanations = automata.predict(np.random.randn(80))
        self.assertGreater(len(explanations), 0)
        first_exp = explanations[0]
        self.assertEqual(len(first_exp["transitions"]), cfg.path_length)
        expected_prob = 1.0
        for t in first_exp["transitions"]:
            expected_prob *= t["probability"]
        self.assertAlmostEqual(first_exp["path_probability"], expected_prob, places=5)

    def test_spec_example(self):
        """
        Proje dökümantasyonundaki örnek senaryoyu doğrular.
        Pattern 'adc' unseen ise 'abc'ye eşlenmeli (distance=1).
        """
        from src.automata.levenshtein import find_nearest_pattern
        known = ["aab", "abc", "bcc"]
        nearest, dist = find_nearest_pattern("adc", known)
        self.assertEqual(nearest, "abc")
        self.assertEqual(dist, 1)

    def test_similarity_and_counterfactual_explanations(self):
        """Yeni eklenen benzerlik ve counterfactual açıklamalarını test eder."""
        cfg = self._make_cfg(threshold=0.1)
        automata = ProbabilisticAutomata(cfg)
        # 3 karakterli kelimelerden oluşan bir veri ile eğit
        # aab -> abc -> bcc -> ccc
        train = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 1.5, 1.0, 0.5, 0.0])
        automata.fit(train)
        
        # Test: normal ve unseen durumlar içeren bir seri
        test = np.array([0.0, 0.6, 1.1, 3.0, 2.0])
        predictions, explanations = automata.predict(test)
        
        self.assertGreater(len(explanations), 0)
        for exp in explanations:
            # similarity explanations key should exist
            self.assertIn("similarity_explanations", exp)
            self.assertIn("counterfactuals", exp)
            
            # If status is unseen, similarity list should be populated (up to 3 items)
            if exp["status"] == "unseen":
                self.assertGreater(len(exp["similarity_explanations"]), 0)
                self.assertLessEqual(len(exp["similarity_explanations"]), 3)
                # closest distance pattern should match mapped_to
                self.assertEqual(exp["similarity_explanations"][0]["pattern"], exp["mapped_to"])
                
            # Counterfactual list should be populated
            # Since the vocab is small, alternative transitions that change decision should be listed
            self.assertLessEqual(len(exp["counterfactuals"]), 3)
            for cf in exp["counterfactuals"]:
                self.assertIn("alternative_pattern", cf)
                self.assertIn("new_decision", cf)
                self.assertNotEqual(cf["new_decision"], exp["decision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

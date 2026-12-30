"""
Birim Testler – PAA, SAX, Levenshtein, Unseen Pattern Yönetimi ve Olasılıksal Otomata.
Levenshtein / unseen testleri proje isterlerine göre zorunludur.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import AutomataConfig  # noqa: E402
from src.automata.levenshtein import find_nearest_pattern, levenshtein_distance  # noqa: E402
from src.automata.paa import PAA  # noqa: E402
from src.automata.probabilistic_automata import ProbabilisticAutomata  # noqa: E402
from src.automata.sax import SAX  # noqa: E402


class TestLevenshtein(unittest.TestCase):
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
        self.assertEqual(levenshtein_distance("abc", "xyz"), 3)

    def test_symmetry(self):
        self.assertEqual(levenshtein_distance("hello", "hallo"), levenshtein_distance("hallo", "hello"))

    def test_classic_example(self):
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)

    def test_example_from_spec(self):
        self.assertEqual(levenshtein_distance("adc", "abc"), 1)


class TestFindNearestPattern(unittest.TestCase):
    def test_exact_match(self):
        nearest, dist = find_nearest_pattern("abc", ["abc", "bcd", "cde"])
        self.assertEqual((nearest, dist), ("abc", 0))

    def test_nearest_is_correct(self):
        nearest, dist = find_nearest_pattern("adc", ["abc", "xyz", "aaa"])
        self.assertEqual((nearest, dist), ("abc", 1))

    def test_empty_known_raises(self):
        with self.assertRaises(ValueError):
            find_nearest_pattern("abc", [])

    def test_spec_example(self):
        """Yönergedeki örnek: unseen='adc' -> 'abc' (distance = 1)."""
        nearest, dist = find_nearest_pattern("adc", ["aab", "abc", "bcc"])
        self.assertEqual((nearest, dist), ("abc", 1))


class TestPAA(unittest.TestCase):
    def test_output_length(self):
        self.assertEqual(len(PAA(segments=3).transform(np.arange(12, dtype=float))), 3)

    def test_segment_mean(self):
        np.testing.assert_allclose(PAA(segments=2).transform(np.array([1.0, 2.0, 3.0, 4.0])), [1.5, 3.5])

    def test_too_short_raises(self):
        with self.assertRaises(ValueError):
            PAA(segments=5).transform(np.array([1.0, 2.0]))

    def test_frame_means_and_remainder(self):
        out = PAA.transform_by_frame(np.array([1.0, 3.0, 5.0, 7.0, 9.0]), 2)
        np.testing.assert_allclose(out, [2.0, 6.0, 9.0])

    def test_frame_reduces_length(self):
        """PAA gerçekten boyut indirgemeli (eski sürümde özdeşlikti)."""
        self.assertEqual(len(PAA.transform_by_frame(np.random.randn(100), 4)), 25)


class TestSAX(unittest.TestCase):
    def test_output_length(self):
        self.assertEqual(len(SAX(3).transform(np.array([0.0, 1.0, -1.0]))), 3)

    def test_breakpoints_alphabet_3(self):
        np.testing.assert_allclose(SAX(3).breakpoints, [-0.4307, 0.4307], atol=1e-3)

    def test_symbol_mapping(self):
        self.assertEqual(SAX(3).transform(np.array([-2.0, 0.0, 2.0])), "abc")

    def test_equiprobable_symbols(self):
        """N(0,1) veride her harf yaklaşık eşit sıklıkta görülmeli."""
        s = SAX(4).transform(np.random.default_rng(0).standard_normal(40000))
        freqs = np.array([s.count(c) for c in "abcd"]) / len(s)
        np.testing.assert_allclose(freqs, 0.25, atol=0.01)

    def test_invalid_alphabet_size(self):
        with self.assertRaises(ValueError):
            SAX(alphabet_size=1)


def _cfg(**kw) -> AutomataConfig:
    cfg = AutomataConfig()
    cfg.window_size, cfg.alphabet_size, cfg.paa_segment_size, cfg.path_length = 3, 3, 1, 2
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


class TestProbabilisticAutomata(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_fit_creates_states(self):
        a = ProbabilisticAutomata(_cfg()).fit(self.rng.standard_normal(300))
        self.assertGreater(a.get_state_count(), 0)

    def test_predict_without_fit_raises(self):
        with self.assertRaises(RuntimeError):
            ProbabilisticAutomata(_cfg()).predict(self.rng.standard_normal(50))

    def test_predictions_are_row_aligned(self):
        """Tahmin sayısı = satır sayısı (eski sürümde pencere sayısıydı ve etiketlerle hizasızdı)."""
        for f in (1, 2, 3):
            a = ProbabilisticAutomata(_cfg(paa_segment_size=f)).fit(self.rng.standard_normal(400))
            pred, sc = a.predict(self.rng.standard_normal(101))
            self.assertEqual(len(pred), 101)
            self.assertEqual(len(sc.row_path_prob), 101)

    def test_transition_probabilities_sum_to_one_with_smoothing(self):
        a = ProbabilisticAutomata(_cfg()).fit(self.rng.standard_normal(500))
        for src in a.get_known_patterns():
            total = sum(a.transition_probability(src, dst) for dst in a.get_known_patterns())
            self.assertAlmostEqual(total, 1.0, places=9)

    def test_mle_transition_probabilities_sum_to_one(self):
        a = ProbabilisticAutomata(_cfg()).fit(self.rng.standard_normal(500))
        for src, targets in a.get_transition_matrix().items():
            self.assertAlmostEqual(sum(targets.values()), 1.0, places=9)

    def test_laplace_smoothing_formula(self):
        """P = (N(i->j) + alpha) / (N(i) + alpha * |S|); görülmemiş geçiş > 0."""
        # "aaabbb" -> pattern'lar (w=3): aaa, aab, abb, bbb
        series = np.array([-2, -2, -2, 0, 0, 0], dtype=float)
        a = ProbabilisticAutomata(_cfg(smoothing_alpha=1.0)).fit(series)
        self.assertEqual(a.get_state_count(), 4)
        self.assertAlmostEqual(a.transition_probability("aaa", "aab"), (1 + 1) / (1 + 4))
        self.assertAlmostEqual(a.transition_probability("aaa", "bbb"), (0 + 1) / (1 + 4))
        self.assertAlmostEqual(a.transition_probability("bbb", "aaa"), 1 / 4)   # çıkışı olmayan durum

    def test_path_probability_is_product_of_transitions(self):
        a = ProbabilisticAutomata(_cfg(path_length=2)).fit(self.rng.standard_normal(600))
        sc = a.score(self.rng.standard_normal(60))
        for j in range(2, len(sc.patterns)):
            e = a.explain(sc, j)
            prod = np.prod([t["probability"] * t["similarity_weight"] for t in e["transitions"]])
            self.assertEqual(len(e["transitions"]), 2)
            self.assertAlmostEqual(e["path_probability"], prod, places=5)

    def test_no_transitions_across_segments(self):
        """Ayrı segmentler (dosyalar) arasında sahte geçiş sayılmamalı."""
        s1 = np.full(6, -2.0)   # sadece 'aaa'
        s2 = np.full(6, 2.0)    # sadece 'ccc'
        a = ProbabilisticAutomata(_cfg()).fit([s1, s2])
        self.assertNotIn("ccc", a.get_transition_matrix().get("aaa", {}))

    def test_unseen_pattern_mapped_with_levenshtein(self):
        """Görülmemiş pattern en yakın bilinen pattern'a eşlenir ve sistem oradan devam eder."""
        series = np.array([-2, -2, -2, 0, 0, 0] * 20, dtype=float)
        a = ProbabilisticAutomata(_cfg()).fit(series)
        known = set(a.get_known_patterns())
        self.assertNotIn("ccc", known)
        resolved, status, dist = a.resolve_pattern("ccc")
        self.assertEqual(status, "unseen")
        self.assertIn(resolved, known)
        self.assertEqual(dist, min(levenshtein_distance("ccc", k) for k in known))
        sc = a.score(np.full(10, 2.0))
        self.assertTrue(all(s == "unseen" for s in sc.status))
        e = a.explain(sc, 3)
        self.assertEqual(e["status"], "unseen")
        self.assertIsNotNone(e["mapped_to"])
        self.assertIn(e["mapped_to"], known)

    def test_unseen_tie_break_is_deterministic(self):
        a = ProbabilisticAutomata(_cfg()).fit(self.rng.standard_normal(300))
        self.assertEqual(a.resolve_pattern("zzz"), a.resolve_pattern("zzz"))

    def test_rare_behaviour_gets_lower_probability(self):
        """Normal davranıştan öğrenilen otomata, beklenmedik sıçramaya düşük olasılık vermeli."""
        normal = np.sin(np.linspace(0, 60 * np.pi, 3000))
        a = ProbabilisticAutomata(_cfg(window_size=4)).fit(normal)
        test = np.sin(np.linspace(0, 4 * np.pi, 200))
        test[100:110] = 3.0 * (-1) ** np.arange(10)          # anomali: hızlı salınım
        sc = a.score(test)
        self.assertLess(sc.row_path_prob[100:112].min(), np.median(sc.row_path_prob[:90]))

    def test_threshold_calibration_on_validation(self):
        normal = np.sin(np.linspace(0, 60 * np.pi, 3000))
        a = ProbabilisticAutomata(_cfg(window_size=4)).fit(normal)
        val = np.sin(np.linspace(0, 8 * np.pi, 400))
        y = np.zeros(400, dtype=int)
        val[200:220] = 3.0 * (-1) ** np.arange(20)
        y[200:220] = 1
        thr = a.calibrate_threshold([val], [y])
        self.assertGreater(thr, 0)
        pred, _ = a.predict(val)
        self.assertGreater(pred[200:220].mean(), pred[:180].mean())

    def test_explanation_structure(self):
        a = ProbabilisticAutomata(_cfg()).fit(self.rng.standard_normal(300))
        sc = a.score(self.rng.standard_normal(80))
        required = {"time_step", "state", "pattern", "status", "mapped_to", "transitions",
                    "probability", "path_probability", "decision", "confidence_score"}
        for j in range(len(sc.patterns)):
            e = a.explain(sc, j)
            self.assertTrue(required.issubset(e), required - set(e))
            self.assertIn(e["decision"], {"normal", "anomaly"})
            self.assertEqual(e["decision"] == "anomaly", e["path_probability"] <= a.threshold)

    def test_explanations_deterministic(self):
        series = self.rng.standard_normal(300)
        test = self.rng.standard_normal(80)
        e1 = ProbabilisticAutomata(_cfg()).fit(series)
        e2 = ProbabilisticAutomata(_cfg()).fit(series)
        self.assertEqual(e1.explain(e1.score(test), 5), e2.explain(e2.score(test), 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)

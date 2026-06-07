"""
Probabilistik Otomata modeli.
PAA + SAX + Sliding Window üzerinden inşa edilir.
Durum geçiş olasılıkları frekans tabanlı öğrenilir.
Anomali tespiti path probability üzerinden yapılır.
"""

import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Set

from configs import AutomataConfig
from src.automata.paa import PAA
from src.automata.sax import SAX
from src.automata.levenshtein import find_nearest_pattern


class ProbabilisticAutomata:
    """
    Probabilistik sonlu otomata tabanlı anomali dedektörü.
    
    Her benzersiz SAX pattern bir durum (state) olarak tanımlanır.
    Durumlar arası geçiş olasılıkları: P(Si -> Sj) = count(Si->Sj) / count(Si)
    """

    def __init__(self, cfg: AutomataConfig):
        self._cfg = cfg
        self._paa = PAA(segments=cfg.window_size)
        self._sax = SAX(alphabet_size=cfg.alphabet_size)

        # Öğrenilen yapılar
        self._known_patterns: Set[str] = set()
        self._transition_counts: Dict[str, Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._transition_probs: Dict[str, Dict[str, float]] = {}
        self._fitted = False

    # ------------------------------------------------------------------ #
    #  EĞITIM                                                              #
    # ------------------------------------------------------------------ #

    def fit(self, series: np.ndarray) -> "ProbabilisticAutomata":
        """
        Zaman serisi üzerinde sliding window ile pattern'ları öğrenir.
        Geçiş olasılıklarını frekans tabanlı hesaplar.
        """
        patterns = self._extract_patterns(series)
        if len(patterns) < 2:
            raise ValueError("Pattern çıkarmak için yeterli veri yok.")

        self._known_patterns = set(patterns)

        # Geçiş sayılarını say
        for i in range(len(patterns) - 1):
            src, dst = patterns[i], patterns[i + 1]
            self._transition_counts[src][dst] += 1

        # Olasılıkları hesapla
        self._compute_probabilities()
        self._fitted = True
        return self

    def _extract_patterns(self, series: np.ndarray) -> List[str]:
        """Sliding window ile SAX pattern'larını çıkarır (adım=1 ile overlapping)."""
        patterns = []
        step = 1  # Overlapping sliding window (step=1) for continuous step-level predictions
        for start in range(0, len(series) - self._cfg.window_size + 1, step):
            window = series[start: start + self._cfg.window_size]
            paa_vals = self._paa.transform(window)
            pattern = self._sax.transform(paa_vals)
            patterns.append(pattern)
        return patterns

    def _compute_probabilities(self) -> None:
        """Geçiş sayılarından olasılık tablosunu hesaplar."""
        for src, targets in self._transition_counts.items():
            total = sum(targets.values())
            self._transition_probs[src] = {
                dst: cnt / total for dst, cnt in targets.items()
            }

    # ------------------------------------------------------------------ #
    #  TAHMİN                                                              #
    # ------------------------------------------------------------------ #

    def predict(self, series: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """
        Zaman serisi üzerinde anomali tespiti yapar.
        Returns:
            predictions: 0/1 dizisi (1 = anomali)
            explanations: her pencere için açıklama sözlüğü
        """
        self._check_fitted()
        patterns = self._extract_patterns(series)
        predictions = []
        explanations = []

        path_len = getattr(self._cfg, "path_length", 2)
        if len(patterns) <= path_len:
            path_len = max(1, len(patterns) - 1)

        for i in range(len(patterns) - path_len):
            sub_patterns = patterns[i : i + path_len + 1]
            explanation, is_anomaly = self._evaluate_path(i, sub_patterns)
            predictions.append(int(is_anomaly))
            explanations.append(explanation)

        if not predictions and patterns:
            last = patterns[-1]
            explanation, is_anomaly = self._evaluate_single(len(patterns) - 1, last)
            predictions.append(int(is_anomaly))
            explanations.append(explanation)

        return np.array(predictions), explanations

    def _evaluate_path(self, i: int, sub_patterns: List[str]) -> Tuple[dict, bool]:
        """Çok adımlı geçiş yolunu değerlendirir."""
        # sub_patterns: [S_i, S_{i+1}, ..., S_{i+k}]
        prev_state = sub_patterns[0]
        incoming_pattern = sub_patterns[1]

        resolved_states = []
        statuses = []
        mapped_states = []
        distances = []

        for p in sub_patterns:
            res, status, mapped, dist = self._resolve_pattern(p)
            resolved_states.append(res)
            statuses.append(status)
            mapped_states.append(mapped)
            distances.append(dist)

        transitions_info = []
        path_prob = 1.0

        for j in range(len(sub_patterns) - 1):
            src = resolved_states[j]
            dst = resolved_states[j+1]
            prob = self._get_transition_prob(src, dst)
            path_prob *= prob
            transitions_info.append((src, dst, prob))

        is_anomaly = path_prob < self._cfg.anomaly_threshold

        explanation = self._build_explanation(
            time_step=i,
            prev_state=prev_state,
            incoming_pattern=incoming_pattern,
            src_status=statuses[0],
            src_mapped=mapped_states[0],
            src_dist=distances[0],
            dst_status=statuses[1],
            dst_mapped=mapped_states[1],
            dst_dist=distances[1],
            transitions=transitions_info,
            path_probability=path_prob,
            is_anomaly=is_anomaly,
        )
        return explanation, is_anomaly

    def _evaluate_single(self, t: int, pattern: str) -> Tuple[dict, bool]:
        """Tek pattern'ı değerlendirir (son adım için)."""
        resolved, status, mapped, dist = self._resolve_pattern(pattern)
        is_seen = status == "seen"
        prob = 0.5 if is_seen else 0.0
        is_anomaly = not is_seen or prob < self._cfg.anomaly_threshold

        explanation = self._build_explanation(
            time_step=t,
            prev_state=None,
            incoming_pattern=pattern,
            src_status=status,
            src_mapped=mapped,
            src_dist=dist,
            dst_status=status,
            dst_mapped=mapped,
            dst_dist=dist,
            transitions=[],
            path_probability=prob,
            is_anomaly=is_anomaly,
        )
        return explanation, is_anomaly

    def _resolve_pattern(self, pattern: str) -> Tuple[str, str, Optional[str], Optional[int]]:
        """
        Pattern'ı çözer. Görülmemişse Levenshtein ile en yakını bulur.
        Returns: (resolved_pattern, status, mapped_to, distance)
        """
        if pattern in self._known_patterns:
            return pattern, "seen", None, None
        known_list = sorted(self._known_patterns)
        nearest, dist = find_nearest_pattern(pattern, known_list)
        return nearest, "unseen", nearest, dist

    def _get_transition_prob(self, src: str, dst: str) -> float:
        """Geçiş olasılığını döner. Bilinmeyen geçiş → 0."""
        return self._transition_probs.get(src, {}).get(dst, 0.0)

    @staticmethod
    def _build_explanation(
        time_step: int,
        prev_state: Optional[str],
        incoming_pattern: str,
        src_status: str,
        src_mapped: Optional[str],
        src_dist: Optional[int],
        dst_status: str,
        dst_mapped: Optional[str],
        dst_dist: Optional[int],
        transitions: List[Tuple[str, str, float]],
        path_probability: float,
        is_anomaly: bool,
    ) -> dict:
        """Açıklama sözlüğünü oluşturur (JSON formatına uygun)."""
        return {
            "time_step": time_step,
            "state": prev_state,
            "pattern": incoming_pattern,
            "status": dst_status,
            "mapped_to": dst_mapped,
            "edit_distance": dst_dist,
            "transitions": [
                {"from": s, "to": d, "probability": round(p, 6)}
                for s, d, p in transitions
            ],
            "path_probability": round(path_probability, 6),
            "decision": "anomaly" if is_anomaly else "normal",
            "confidence_score": round(path_probability, 6),
        }

    # ------------------------------------------------------------------ #
    #  YARDIMCI                                                            #
    # ------------------------------------------------------------------ #

    def get_state_count(self) -> int:
        return len(self._known_patterns)

    def get_transition_density(self) -> int:
        """Toplam geçiş sayısı."""
        return sum(
            len(targets) for targets in self._transition_probs.values()
        )

    def get_transition_matrix(self) -> Dict[str, Dict[str, float]]:
        return dict(self._transition_probs)

    def get_known_patterns(self) -> List[str]:
        return sorted(self._known_patterns)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model henüz fit edilmedi. Önce fit() çağrın.")

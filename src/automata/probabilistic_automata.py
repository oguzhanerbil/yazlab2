"""
Olasılıksal Otomata modeli (1. dereceden Markov yapısı).

İnşa adımları:
  1. PAA      : ham seri `paa_segment_size` noktalık çerçevelerin ortalamasına indirgenir
  2. SAX      : her PAA değeri N(0,1) eşit olasılıklı kesim noktalarıyla bir harfe dönüşür
  3. Sliding window: SAX dizisi üzerinde `window_size` uzunluklu pencere birer adım kayar;
                 her benzersiz pencere (pattern) bir DURUM'dur
  4. Geçiş olasılıkları (Laplace smoothing ile):
                 P(Sj | Si) = (N(Si->Sj) + alpha) / (N(Si) + alpha * |S|)
  5. Path probability: son L geçişin olasılıklarının çarpımı
                 P(path) = prod_k P(S_k | S_{k-1}) * sim_k
     sim_k = penalty ** edit_distance (seen pattern için 1)
  6. Karar     : P(path) <= eşik  -> ANOMALY, aksi halde NORMAL
                 Eşik doğrulama kümesinde F1'i maksimize edecek şekilde seçilir.

Unseen pattern: eğitim sözlüğünde olmayan pattern Levenshtein mesafesi en küçük
bilinen pattern'a eşlenir ve sistem o durumdan devam eder.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import precision_recall_curve

from configs import AutomataConfig
from src.automata.levenshtein import levenshtein_distance
from src.automata.paa import PAA
from src.automata.sax import SAX

_EPS = 1e-300


@dataclass
class SeriesScore:
    """Bir serinin otomata tarafından skorlanmış hâli (açıklama ve metrikler için)."""
    symbols: str
    patterns: List[str]
    resolved: List[str]
    status: List[str]                 # "seen" / "unseen"
    distances: List[int]
    similarity: np.ndarray            # penalty ** distance
    step_probs: np.ndarray            # her geçişin ham (smoothed) olasılığı; index 0 için nan
    pattern_path_prob: np.ndarray     # her pattern için path probability
    row_path_prob: np.ndarray         # her ham satır için path probability (hizalanmış)
    row_pattern_index: np.ndarray     # her satırın kararını veren pattern indeksi (-1: yok)
    n_rows: int


class ProbabilisticAutomata:
    """Probabilistik sonlu otomata tabanlı, yorumlanabilir anomali dedektörü."""

    def __init__(self, cfg: AutomataConfig):
        self._cfg = cfg
        self._w = int(cfg.window_size)
        self._f = int(cfg.paa_segment_size)
        self._L = max(1, int(cfg.path_length))
        self._alpha = float(cfg.smoothing_alpha)
        self._penalty = float(cfg.unseen_distance_penalty)
        self._sax = SAX(alphabet_size=cfg.alphabet_size)

        self._state_freq: Counter = Counter()
        self._transition_counts: Dict[str, Counter] = defaultdict(Counter)
        self._out_totals: Dict[str, int] = {}
        self._known_sorted: List[str] = []
        self._resolve_cache: Dict[str, Tuple[str, int]] = {}
        self.threshold: float = float(cfg.default_threshold)
        self._fitted = False

    # ------------------------------------------------------------------ #
    #  SEMBOLİK DÖNÜŞÜM                                                    #
    # ------------------------------------------------------------------ #
    def symbolize(self, series: np.ndarray) -> str:
        """PAA (çerçeve ortalaması) + SAX -> sembol dizisi."""
        return self._sax.transform(PAA.transform_by_frame(series, self._f))

    def extract_patterns(self, symbols: str) -> List[str]:
        """Sliding window (adım = 1) ile pattern (durum) dizisi."""
        return [symbols[j:j + self._w] for j in range(len(symbols) - self._w + 1)]

    # ------------------------------------------------------------------ #
    #  EĞİTİM                                                              #
    # ------------------------------------------------------------------ #
    def fit(self, segments) -> "ProbabilisticAutomata":
        """
        segments: tek bir 1-D dizi ya da 1-D dizilerden oluşan liste.
        Geçişler yalnızca bir segmentin İÇİNDE sayılır (dosya/parça sınırında sahte geçiş yok).
        """
        if isinstance(segments, np.ndarray) and segments.ndim == 1:
            segments = [segments]
        for seg in segments:
            patterns = self.extract_patterns(self.symbolize(np.asarray(seg, dtype=float)))
            self._state_freq.update(patterns)
            for src, dst in zip(patterns[:-1], patterns[1:]):
                self._transition_counts[src][dst] += 1
        if len(self._state_freq) == 0 or sum(sum(c.values()) for c in self._transition_counts.values()) == 0:
            raise ValueError("Pattern/geçiş çıkarmak için yeterli eğitim verisi yok.")
        self._out_totals = {s: sum(c.values()) for s, c in self._transition_counts.items()}
        self._known_sorted = sorted(self._state_freq)
        self._resolve_cache = {}
        self._fitted = True
        return self

    # ------------------------------------------------------------------ #
    #  OLASILIKLAR                                                         #
    # ------------------------------------------------------------------ #
    def transition_probability(self, src: str, dst: str) -> float:
        """Laplace smoothing uygulanmış P(dst | src). src/dst bilinen durumlar olmalı."""
        n_states = len(self._state_freq)
        count = self._transition_counts.get(src, {}).get(dst, 0)
        total = self._out_totals.get(src, 0)
        return (count + self._alpha) / (total + self._alpha * n_states)

    def state_probability(self, state: str) -> float:
        """Laplace smoothing uygulanmış durum (başlangıç) olasılığı pi(S)."""
        n_states = len(self._state_freq)
        total = sum(self._state_freq.values())
        return (self._state_freq.get(state, 0) + self._alpha) / (total + self._alpha * n_states)

    def resolve_pattern(self, pattern: str) -> Tuple[str, str, int]:
        """
        (resolved_state, status, edit_distance). Görülmemiş pattern Levenshtein ile
        en yakın bilinen pattern'a eşlenir; eşitlikte eğitimde daha sık görülen,
        o da eşitse alfabetik olarak önce gelen seçilir (deterministik).
        """
        if pattern in self._state_freq:
            return pattern, "seen", 0
        if pattern not in self._resolve_cache:
            best = min(
                self._known_sorted,
                key=lambda k: (levenshtein_distance(pattern, k), -self._state_freq[k], k),
            )
            self._resolve_cache[pattern] = (best, levenshtein_distance(pattern, best))
        best, dist = self._resolve_cache[pattern]
        return best, "unseen", dist

    # ------------------------------------------------------------------ #
    #  SKORLAMA                                                            #
    # ------------------------------------------------------------------ #
    def score(self, series: np.ndarray) -> SeriesScore:
        """Seriyi skorlar; satır bazlı hizalanmış path probability üretir."""
        self._check_fitted()
        series = np.asarray(series, dtype=float)
        n_rows = len(series)
        symbols = self.symbolize(series)
        patterns = self.extract_patterns(symbols)
        m = len(patterns)

        resolved, status, distances = [], [], []
        for p in patterns:
            r, s, d = self.resolve_pattern(p)
            resolved.append(r)
            status.append(s)
            distances.append(d)
        similarity = np.power(self._penalty, np.asarray(distances, dtype=float)) if m else np.array([])

        step_probs = np.full(m, np.nan)
        for k in range(1, m):
            step_probs[k] = self.transition_probability(resolved[k - 1], resolved[k])
        weighted = step_probs * similarity if m else step_probs

        # log uzayında kayan toplam -> path probability
        path_prob = np.ones(m)
        if m >= 2:
            logw = np.log(np.clip(weighted[1:], _EPS, None))
            csum = np.concatenate([[0.0], np.cumsum(logw)])          # csum[k] = sum_{1..k}
            j = np.arange(1, m)
            path_prob[1:] = np.exp(csum[j] - csum[np.maximum(0, j - self._L)])
            path_prob[0] = path_prob[1]                               # ilk pattern: geçiş yok
        if self._cfg.include_state_prior and m >= 1:
            first = np.maximum(0, np.arange(m) - self._L)             # yolun ilk durumu
            pi = np.array([self.state_probability(resolved[i]) for i in range(m)])
            path_prob = path_prob * pi[first]

        # satır -> pattern eşlemesi: satır r, SAX sembolü e = r // f; o sembolde biten pattern j = e - w + 1
        row_pattern = np.arange(n_rows) // self._f - self._w + 1
        if m == 0:
            row_pattern[:] = -1
            row_prob = np.ones(n_rows)
        else:
            row_pattern = np.clip(row_pattern, 0, m - 1)
            row_prob = path_prob[row_pattern]

        return SeriesScore(
            symbols=symbols, patterns=patterns, resolved=resolved, status=status,
            distances=distances, similarity=similarity, step_probs=step_probs,
            pattern_path_prob=path_prob, row_path_prob=row_prob,
            row_pattern_index=row_pattern, n_rows=n_rows,
        )

    @staticmethod
    def anomaly_score(path_prob: np.ndarray) -> np.ndarray:
        """Büyük = daha anormal: -log10(path probability). ROC/PR için kullanılır."""
        return -np.log10(np.clip(path_prob, _EPS, None))

    def calibrate_threshold(self, series_list: Sequence[np.ndarray], labels_list: Sequence[np.ndarray]) -> float:
        """Doğrulama verisinde F1'i maksimize eden path-probability eşiğini seçer."""
        probs = np.concatenate([self.score(s).row_path_prob for s in series_list])
        y = np.concatenate([np.asarray(l, dtype=int) for l in labels_list])
        if y.min() == y.max():
            self.threshold = float(self._cfg.default_threshold)
            return self.threshold
        scores = self.anomaly_score(probs)
        prec, rec, thr = precision_recall_curve(y, scores)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        best = thr[int(np.nanargmax(f1))]
        self.threshold = float(10 ** (-best))
        return self.threshold

    def predict(self, series: np.ndarray, threshold: Optional[float] = None) -> Tuple[np.ndarray, SeriesScore]:
        """Satır bazlı 0/1 tahmin (1 = anomali) ve skor nesnesi."""
        thr = self.threshold if threshold is None else threshold
        sc = self.score(series)
        return (sc.row_path_prob <= thr).astype(int), sc

    # ------------------------------------------------------------------ #
    #  AÇIKLAMA                                                            #
    # ------------------------------------------------------------------ #
    def explain(self, sc: SeriesScore, j: int, threshold: Optional[float] = None) -> dict:
        """
        j. pattern için deterministik açıklama (proje yönergesindeki JSON formatı + ayrıntılar).
        Tüm değerler modelin iç hesaplamalarından doğrudan okunur.
        """
        thr = self.threshold if threshold is None else threshold
        m = len(sc.patterns)
        if not 0 <= j < m:
            raise IndexError("Geçersiz pattern indeksi.")
        start = max(1, j - self._L + 1)
        transitions = []
        for k in range(start, j + 1):
            transitions.append({
                "from": sc.resolved[k - 1],
                "to": sc.resolved[k],
                "probability": round(float(sc.step_probs[k]), 6),
                "similarity_weight": round(float(sc.similarity[k]), 6),
            })
        prob = float(sc.pattern_path_prob[j])
        is_anomaly = prob <= thr
        if prob <= thr:
            level = "Low"
        elif prob <= math.sqrt(thr):
            level = "Medium"
        else:
            level = "High"
        rows = np.where(sc.row_pattern_index == j)[0]
        return {
            "time_step": int(j),
            "rows": [int(rows.min()), int(rows.max())] if len(rows) else None,
            "state": sc.patterns[j - 1] if j > 0 else None,
            # önceki durum da unseen ise geçişler eşlendiği state üzerinden devam eder
            "state_mapped_to": (sc.resolved[j - 1]
                                if j > 0 and sc.status[j - 1] == "unseen" else None),
            "pattern": sc.patterns[j],
            "status": sc.status[j],
            "mapped_to": sc.resolved[j] if sc.status[j] == "unseen" else None,
            "edit_distance": int(sc.distances[j]) if sc.status[j] == "unseen" else None,
            "transitions": transitions,
            "probability": round(prob, 8),
            "path_probability": round(prob, 8),
            "threshold": round(float(thr), 8),
            "decision": "anomaly" if is_anomaly else "normal",
            "confidence_score": round(prob, 8),
            "confidence_level": level,
        }

    def counterfactual(self, sc: SeriesScore, j: int, top_k: int = 3) -> List[dict]:
        """
        Karşıt durum analizi: j. adımda gelen pattern yerine, önceki durumdan en olası
        alternatif pattern'lar gelseydi path probability ne olurdu?
        """
        if j < 1:
            return []
        prev = sc.resolved[j - 1]
        candidates = sorted(self._transition_counts.get(prev, {}).items(), key=lambda kv: -kv[1])[:top_k]
        base = float(sc.pattern_path_prob[j])
        actual = float(sc.step_probs[j] * sc.similarity[j])
        out = []
        for dst, _ in candidates:
            p = self.transition_probability(prev, dst)
            new_path = base / max(actual, _EPS) * p
            out.append({
                "alternative_pattern": dst,
                "transition_probability": round(p, 6),
                "path_probability": round(new_path, 8),
                "decision": "anomaly" if new_path <= self.threshold else "normal",
            })
        return out

    # ------------------------------------------------------------------ #
    #  YARDIMCI                                                            #
    # ------------------------------------------------------------------ #
    def get_state_count(self) -> int:
        return len(self._state_freq)

    def get_transition_count(self) -> int:
        """Eğitimde gözlenen farklı geçiş (kenar) sayısı."""
        return sum(len(c) for c in self._transition_counts.values())

    def get_transition_density(self) -> float:
        """Gözlenen kenar sayısı / |S|^2."""
        n = self.get_state_count()
        return self.get_transition_count() / (n * n) if n else 0.0

    def get_transition_matrix(self, smoothed: bool = False, top_n: Optional[int] = None) -> Dict[str, Dict[str, float]]:
        """
        Geçiş olasılık tablosu. smoothed=False: yalnız gözlenen kenarlar (MLE).
        top_n: en sık görülen top_n durumla sınırla (görselleştirme için).
        """
        states = [s for s, _ in self._state_freq.most_common(top_n)] if top_n else self._known_sorted
        keep = set(states)
        out: Dict[str, Dict[str, float]] = {}
        for src in states:
            if smoothed:
                out[src] = {dst: self.transition_probability(src, dst) for dst in states}
            else:
                total = self._out_totals.get(src, 0)
                if total:
                    out[src] = {d: c / total for d, c in self._transition_counts[src].items() if d in keep}
        return out

    def get_state_frequencies(self) -> Dict[str, int]:
        return dict(self._state_freq)

    def get_known_patterns(self) -> List[str]:
        return list(self._known_sorted)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model henüz fit edilmedi. Önce fit() çağırın.")

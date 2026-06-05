"""
Levenshtein (Edit Distance) algoritması.
Unseen pattern'ları en yakın bilinen pattern'a eşler.
"""

from typing import List, Tuple


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    İki string arasındaki Levenshtein mesafesini hesaplar.
    Dinamik programlama ile O(m*n) zaman ve O(min(m,n)) alan karmaşıklığı.
    """
    m, n = len(s1), len(s2)
    if m < n:
        s1, s2, m, n = s2, s1, n, m
    # Yalnızca iki satır gerekli
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[n]


def find_nearest_pattern(
    unknown: str, known_patterns: List[str]
) -> Tuple[str, int]:
    """
    Bilinmeyen pattern'ı en yakın bilinen pattern ile eşler.
    Returns: (en yakın pattern, mesafe)
    """
    if not known_patterns:
        raise ValueError("Bilinen pattern listesi boş.")
    best_pattern = known_patterns[0]
    best_dist = levenshtein_distance(unknown, known_patterns[0])
    for pat in known_patterns[1:]:
        dist = levenshtein_distance(unknown, pat)
        if dist < best_dist:
            best_dist = dist
            best_pattern = pat
    return best_pattern, best_dist

"""
Olasılıksal Açıklanabilirlik Modülü.
Otomata modelinin iç yapısına dayalı deterministik açıklamalar üretir.
"""

import json
from typing import List, Optional
from src.automata.probabilistic_automata import ProbabilisticAutomata


class ExplainabilityEngine:
    """
    Her karar için durum, pattern, geçiş olasılıkları ve güven skoru üretir.
    Çıktı JSON veya tablo formatında sunulabilir.
    """

    def __init__(self, automata: ProbabilisticAutomata):
        self._automata = automata

    def format_decision(self, explanation: dict) -> str:
        """Tek bir açıklamayı SYSTEM DECISION formatında döner."""
        lines = [
            "[SYSTEM DECISION]",
            f"Time Step    : {explanation['time_step']}",
            f"Current State: {explanation['state'] or 'N/A'}",
            f"Incoming Pat.: {explanation['pattern']}",
            f"Status       : {explanation['status'].upper()}",
        ]
        if explanation.get("mapped_to"):
            lines.append(f"Nearest Pat. : {explanation['mapped_to']} "
                          f"(edit_dist = {explanation['edit_distance']})")
            
        if explanation.get("similarity_explanations"):
            sims = ", ".join(f"{item['pattern']}(dist={item['distance']})" for item in explanation["similarity_explanations"])
            lines.append(f"Similarity   : {sims}")

        if explanation["transitions"]:
            lines.append("Transitions  :")
            for t in explanation["transitions"]:
                lines.append(f"  {t['from']} -> {t['to']} : {t['probability']:.4f}")
                
        lines += [
            f"Path Prob.   : {explanation['path_probability']:.6f}",
            f"Decision     : {explanation['decision'].upper()}",
            f"Confidence   : {explanation['confidence_score']:.6f}",
        ]

        if explanation.get("counterfactuals"):
            lines.append("Counterfactuals:")
            for cf in explanation["counterfactuals"]:
                lines.append(f"  If pattern was '{cf['alternative_pattern']}' -> decision: {cf['new_decision'].upper()} (edit_dist={cf['edit_distance']}, path_prob={cf['path_probability']:.6f})")
                
        return "\n".join(lines)

    def format_json(self, explanation: dict) -> str:
        """Açıklamayı JSON string olarak döner."""
        return json.dumps(explanation, indent=2, ensure_ascii=False)

    def summarize_sequence(self, explanations: List[dict]) -> dict:
        """Tüm açıklama dizisi için özet istatistikler üretir."""
        total = len(explanations)
        anomalies = sum(1 for e in explanations if e["decision"] == "anomaly")
        unseen = sum(1 for e in explanations if e["status"] == "unseen")
        probs = [e["path_probability"] for e in explanations]
        return {
            "total_windows": total,
            "anomaly_count": anomalies,
            "normal_count": total - anomalies,
            "unseen_count": unseen,
            "anomaly_rate": round(anomalies / total, 4) if total else 0,
            "avg_path_probability": round(sum(probs) / len(probs), 6) if probs else 0,
            "min_path_probability": round(min(probs), 6) if probs else 0,
            "max_path_probability": round(max(probs), 6) if probs else 0,
        }

    def print_report(
        self,
        explanations: List[dict],
        max_display: int = 5,
        fmt: str = "text",
    ) -> None:
        """Açıklama raporunu yazdırır."""
        summary = self.summarize_sequence(explanations)
        print("=" * 60)
        print("AÇIKLANABILIRLIK RAPORU")
        print("=" * 60)
        print(f"Toplam pencere   : {summary['total_windows']}")
        print(f"Anomali          : {summary['anomaly_count']}")
        print(f"Normal           : {summary['normal_count']}")
        print(f"Unseen           : {summary['unseen_count']}")
        print(f"Anomali oranı    : {summary['anomaly_rate']:.2%}")
        print(f"Ort. path prob.  : {summary['avg_path_probability']:.6f}")
        print("=" * 60)
        print(f"\nİlk {min(max_display, len(explanations))} karar:\n")
        for exp in explanations[:max_display]:
            if fmt == "json":
                print(self.format_json(exp))
            else:
                print(self.format_decision(exp))
            print("-" * 40)

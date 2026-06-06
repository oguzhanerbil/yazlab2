"""
Modeller Arasındaki Farkların İstatistiksel Anlamlılığını Wilcoxon Testi İle Hesaplayan Script.
"""

import os
import sys
import json
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from configs import config

def run_tests():
    print("=== İSTATİSTİKSEL ANALİZ (WILCOXON SIGNED-RANK TEST) ===")
    
    skab_results_path = os.path.join(config.experiment.results_dir, "skab_results.json")
    if not os.path.exists(skab_results_path):
        print(f"Hata: SKAB sonuç dosyası bulunamadı: {skab_results_path}")
        return

    with open(skab_results_path, "r") as f:
        skab_data = json.load(f)

    # 1. Her model için 25 fold*seed F1-score'unu topla (orijinal senaryo)
    model_f1s = {}
    for entry in skab_data:
        model_name = entry["model"]
        scenario = entry.get("scenario", "original")
        if scenario == "original":
            f1 = entry["metrics"].get("f1", 0.0)
            if model_name not in model_f1s:
                model_f1s[model_name] = []
            model_f1s[model_name].append(f1)

    models = list(model_f1s.keys())
    print(f"Bulunan modeller: {models}")
    for m in models:
        print(f"{m} - Toplam F1 sayısı: {len(model_f1s[m])}, Ortalama: {np.mean(model_f1s[m]):.4f}")

    print("\nPairwise Wilcoxon P-Values (SKAB - Original Scenario):")
    print("-" * 50)
    
    # Wilcoxon testini ikili olarak uygula
    results_table = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            scores1 = model_f1s[m1]
            scores2 = model_f1s[m2]
            
            # Değerlerin boyutunu eşitle (garanti amaçlı)
            min_len = min(len(scores1), len(scores2))
            s1 = np.array(scores1[:min_len])
            s2 = np.array(scores2[:min_len])
            
            # Fark sıfırdan farklı olan durumları kontrol et
            if np.all(s1 == s2):
                p_val = 1.0
                stat = 0.0
            else:
                try:
                    stat, p_val = wilcoxon(s1, s2)
                except Exception as e:
                    stat, p_val = 0.0, 1.0
            
            sig = "ANLAMLI" if p_val < 0.05 else "ANLAMSIZ"
            print(f"{m1:12s} vs {m2:12s} | Stat = {stat:6.1f} | P-Value = {p_val:.6f} ({sig})")
            results_table.append({
                "model_1": m1,
                "model_2": m2,
                "statistic": float(stat),
                "p_value": float(p_val),
                "significant": bool(p_val < 0.05)
            })
            
    # Sonuçları JSON olarak kaydet
    out_path = os.path.join(config.experiment.results_dir, "statistical_tests.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_table, f, indent=2)
    print(f"\nİstatistiksel test sonuçları kaydedildi: {out_path}")

if __name__ == "__main__":
    run_tests()

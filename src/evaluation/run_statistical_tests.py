"""
Model farklarının istatistiksel anlamlılığı.

SKAB   : Wilcoxon işaretli sıra testi, eşleştirilmiş (seed, fold) F1 değerleri
         (5 seed x 5 fold = 25 çift) + Holm düzeltmesi. Ayrıca her model için
         original vs noise eşleştirilmiş Wilcoxon (gürültü etkisi anlamlı mı?).
BATADAL: McNemar testi, aynı zaman sıralı test satırlarında ikili model tahminleri
         (her seed için ayrı) + Holm düzeltmesi. 5 seed ile Wilcoxon'un en küçük
         iki yönlü p-değeri 0.0625 olduğundan Wilcoxon yalnızca bilgi amaçlıdır.
"""

import itertools
import json
import os
from typing import Dict, List

import numpy as np

from configs import config
from src.evaluation.metrics import holm_correction, mcnemar_test, wilcoxon_test


def _load(name: str) -> List[dict]:
    path = os.path.join(config.experiment.results_dir, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _paired_f1(records: List[dict], scenario: str) -> Dict[str, Dict[tuple, float]]:
    out: Dict[str, Dict[tuple, float]] = {}
    for r in records:
        if r["model"].startswith("_") or r.get("scenario") != scenario or "f1" not in r:
            continue
        out.setdefault(r["model"], {})[(r.get("seed"), r.get("fold"))] = r["f1"]
    return out


def skab_tests(records: List[dict]) -> dict:
    alpha = config.experiment.significance_level
    f1 = _paired_f1(records, "original")
    models = list(f1)
    pairs = []
    for a, b in itertools.combinations(models, 2):
        keys = sorted(set(f1[a]) & set(f1[b]), key=str)
        sa, sb = [f1[a][k] for k in keys], [f1[b][k] for k in keys]
        stat, p = wilcoxon_test(sa, sb)
        pairs.append({"model_1": a, "model_2": b, "n_pairs": len(keys),
                      "mean_f1_1": float(np.mean(sa)), "mean_f1_2": float(np.mean(sb)),
                      "median_diff": float(np.median(np.array(sa) - np.array(sb))),
                      "statistic": stat, "p_value": p})
    for p, adj in zip(pairs, holm_correction([x["p_value"] for x in pairs])):
        p["p_holm"] = adj
        p["significant"] = bool(adj < alpha)

    noise = _paired_f1(records, "noise")
    robustness = []
    for m in models:
        keys = sorted(set(f1[m]) & set(noise.get(m, {})), key=str)
        so, sn = [f1[m][k] for k in keys], [noise[m][k] for k in keys]
        stat, p = wilcoxon_test(so, sn)
        robustness.append({"model": m, "mean_original": float(np.mean(so)), "mean_noise": float(np.mean(sn)),
                           "mean_drop": float(np.mean(np.array(so) - np.array(sn))),
                           "statistic": stat, "p_value": p, "significant": bool(p < alpha)})
    return {"test": "Wilcoxon signed-rank (paired seed x fold F1), Holm", "pairwise": pairs,
            "original_vs_noise": robustness}


def batadal_tests(records: List[dict]) -> dict:
    alpha = config.experiment.significance_level
    path = os.path.join(config.experiment.results_dir, "batadal_test_predictions.npz")
    out = {"test": "McNemar (aynı test satırları, seed bazında), Holm", "per_seed": {}, "wilcoxon_info": []}
    if os.path.exists(path):
        data = np.load(path, allow_pickle=True)
        y = data["y_test"]
        preds: Dict[int, Dict[str, np.ndarray]] = {}
        for key in data.files:
            if "__" in key:
                seed, model = key.split("__", 1)
                preds.setdefault(int(seed), {})[model] = data[key]
        for seed, pm in preds.items():
            rows = []
            for a, b in itertools.combinations(list(pm), 2):
                res = mcnemar_test(y, pm[a], pm[b])
                rows.append({"model_1": a, "model_2": b, **res})
            for r, adj in zip(rows, holm_correction([r["p_value"] for r in rows])):
                r["p_holm"] = adj
                r["significant"] = bool(adj < alpha)
            out["per_seed"][str(seed)] = rows
    f1 = _paired_f1(records, "original")
    for a, b in itertools.combinations(list(f1), 2):
        keys = sorted(set(f1[a]) & set(f1[b]), key=str)
        stat, p = wilcoxon_test([f1[a][k] for k in keys], [f1[b][k] for k in keys])
        out["wilcoxon_info"].append({"model_1": a, "model_2": b, "n_pairs": len(keys), "p_value": p})
    return out


def run_tests() -> dict:
    results = {}
    skab = _load("skab_results.json")
    if skab:
        results["SKAB"] = skab_tests(skab)
    bat = _load("batadal_results.json")
    if bat:
        results["BATADAL"] = batadal_tests(bat)
    out_path = os.path.join(config.experiment.results_dir, "statistical_tests.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"İstatistiksel test sonuçları kaydedildi: {out_path}")
    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    run_tests()

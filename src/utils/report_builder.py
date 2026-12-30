"""
Sonuç raporu üretici.
results/*.json dosyalarından:
  - results/summary.json            : tüm özet istatistikler
  - results/summary_tables.md       : README'ye girecek Markdown tabloları
  - results/*.png                   : zorunlu görseller
  - results/{DS}_explanations.json  : açıklanabilirlik örnekleri (JSON formatı)
"""

import json
import os
import pickle
from collections import defaultdict
from typing import Dict, List

import numpy as np

from configs import config
from src.utils.visualizer import (
    plot_automata_state_diagram,
    plot_confusion_grid,
    plot_model_comparison,
    plot_noise_robustness,
    plot_parameter_sensitivity,
    plot_roc_pr,
    plot_timeline,
    plot_transition_heatmap,
)

MODEL_ORDER = ["Automata", "LSTM", "GRU", "1D-CNN"]
RES = lambda *p: os.path.join(config.experiment.results_dir, *p)  # noqa: E731


def _load(name):
    if not os.path.exists(RES(name)):
        return None
    with open(RES(name), encoding="utf-8") as fh:
        return json.load(fh)


def _ms(vals, digits=4):
    vals = np.array([v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=float)
    if len(vals) == 0:
        return "–"
    return f"{vals.mean():.{digits}f} ± {vals.std():.{digits}f}"


def _agg(records, model, scenario, key):
    return [r[key] for r in records if r["model"] == model and r.get("scenario") == scenario and key in r
            and r[key] is not None]


def _models(records):
    present = {r["model"] for r in records}
    return [m for m in MODEL_ORDER if m in present]


def _summary(records) -> dict:
    out = defaultdict(dict)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "f1_oracle", "specificity", "train_time_s",
            "infer_time_s", "threshold", "n_states", "n_transitions", "transition_density", "det_rate", "map_acc",
            "unseen_rows", "anomaly_rate_in_unseen", "unseen_pattern_rate", "mean_edit_distance", "epochs_trained"]
    for m in _models(records):
        for sc in config.experiment.scenarios:
            d = {}
            for k in keys:
                v = np.array(_agg(records, m, sc, k), dtype=float)
                v = v[~np.isnan(v)]
                if len(v):
                    d[k] = {"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}
            out[m][sc] = d
    return dict(out)


def _trivial_f1(records) -> float:
    rates = [r["positives"] / r["n"] for r in records if r["model"] == "Automata" and r.get("scenario") == "original"]
    p = float(np.mean(rates))
    return 2 * p / (1 + p)


def _noise_curves(records):
    curves = defaultdict(list)
    levels = None
    for r in records:
        if r["model"] == "_noise_curve":
            levels = r["levels"]
            for m, v in r["f1"].items():
                curves[m].append(v)
    return levels, {m: {"mean": np.mean(v, axis=0), "std": np.std(v, axis=0)} for m, v in curves.items()}


# ---------------------------------------------------------------------- #
def _tables(name, records, stats) -> List[str]:
    L = []
    models = _models(records)
    L.append(f"### {name}: temel performans (orijinal test, ortalama ± std)\n")
    L.append("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1* |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in models:
        row = [_ms(_agg(records, m, "original", k)) for k in
               ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "f1_oracle"]]
        L.append(f"| {m} | " + " | ".join(row) + " |")
    L.append(f"\n*Hepsine 'anomali' diyen taban çizginin F1'i: {_trivial_f1(records):.4f}. "
             "Oracle F1: eşik test kümesinde seçilseydi ulaşılabilecek üst sınır (yalnızca sıralama kalitesi ile "
             "eşik kalibrasyonunu ayırmak için; model seçiminde kullanılmaz).*\n")

    L.append(f"### {name}: gürültü ve unseen analizi\n")
    L.append("| Model | Orijinal F1 | Gürültülü F1 (σ=%.2f) | ΔF1 | Unseen F1 | Det. Rate | Map. Acc. | Unseen satır |"
             % config.experiment.noise_std)
    L.append("|---|---|---|---|---|---|---|---|")
    for m in models:
        o = np.array(_agg(records, m, "original", "f1"))
        nz = np.array(_agg(records, m, "noise", "f1"))
        d = _ms(o - nz) if len(o) == len(nz) and len(o) else "–"
        L.append(f"| {m} | {_ms(o)} | {_ms(nz)} | {d} | {_ms(_agg(records, m, 'unseen', 'f1'))} | "
                 f"{_ms(_agg(records, m, 'unseen', 'det_rate'))} | {_ms(_agg(records, m, 'unseen', 'map_acc'))} | "
                 f"{_ms(_agg(records, m, 'unseen', 'unseen_rows'), 1)} |")
    au = [r for r in records if r["model"] == "Automata" and r.get("scenario") == "unseen"]
    if au:
        L.append(f"\n*Otomata: test pattern'larının unseen oranı {_ms([r.get('unseen_pattern_rate') for r in au])}, "
                 f"unseen satırlardaki gerçek anomali oranı {_ms([r.get('anomaly_rate_in_unseen') for r in au])}, "
                 f"ortalama Levenshtein mesafesi {_ms([r.get('mean_edit_distance') for r in au], 2)}.*\n")

    L.append(f"### {name}: çalışma süreleri ve model yapısı\n")
    L.append("| Model | Eğitim süresi (s) | Çıkarım süresi (s) | Seçilen eşik | Epoch / Durum sayısı |")
    L.append("|---|---|---|---|---|")
    for m in models:
        extra = _ms(_agg(records, m, "original", "n_states"), 1) if m == "Automata" else \
            _ms(_agg(records, m, "original", "epochs_trained"), 1)
        L.append(f"| {m} | {_ms(_agg(records, m, 'original', 'train_time_s'), 2)} | "
                 f"{_ms(_agg(records, m, 'original', 'infer_time_s'), 3)} | "
                 f"{_ms(_agg(records, m, 'original', 'threshold'), 4)} | {extra} |")

    has_fold = any(r.get("fold") is not None for r in records)
    if has_fold:
        L.append(f"\n### {name}: fold bazlı sonuçlar (F1, orijinal; her hücre bir seed × fold)\n")
        L.append("| Seed | Fold | Test dosyaları | " + " | ".join(models) + " |")
        L.append("|---|---|---|" + "---|" * len(models))
        keys = sorted({(r["seed"], r["fold"]) for r in records if r.get("fold") is not None}, key=lambda k: (k[0], k[1]))
        for s, f in keys:
            files = next((r.get("test_files") for r in records if r.get("seed") == s and r.get("fold") == f), [])
            vals = []
            for m in models:
                v = [r["f1"] for r in records if r["model"] == m and r.get("scenario") == "original"
                     and r.get("seed") == s and r.get("fold") == f]
                vals.append(f"{v[0]:.3f}" if v else "–")
            L.append(f"| {s} | {f + 1} | {', '.join(files)} | " + " | ".join(vals) + " |")
    else:
        L.append(f"\n### {name}: zaman sıralı test kümesi, seed bazlı sonuçlar (F1 / Recall / Precision)\n")
        L.append("| Seed | " + " | ".join(models) + " |")
        L.append("|---|" + "---|" * len(models))
        for s in config.experiment.random_seeds:
            cells = []
            for m in models:
                r = next((r for r in records if r["model"] == m and r.get("scenario") == "original"
                          and r.get("seed") == s), None)
                cells.append(f"{r['f1']:.3f} / {r['recall']:.3f} / {r['precision']:.3f}" if r else "–")
            L.append(f"| {s} | " + " | ".join(cells) + " |")

    if stats:
        L.append(f"\n### {name}: istatistiksel testler\n")
        if "pairwise" in stats:
            L.append("Wilcoxon işaretli sıra testi (eşleştirilmiş seed × fold F1, n=25), Holm düzeltmeli:\n")
            L.append("| Model 1 | Model 2 | Ort. F1 (1) | Ort. F1 (2) | Medyan fark | p | p (Holm) | Anlamlı |")
            L.append("|---|---|---|---|---|---|---|---|")
            for p in stats["pairwise"]:
                L.append(f"| {p['model_1']} | {p['model_2']} | {p['mean_f1_1']:.4f} | {p['mean_f1_2']:.4f} | "
                         f"{p['median_diff']:+.4f} | {p['p_value']:.2e} | {p['p_holm']:.2e} | "
                         f"{'evet' if p['significant'] else 'hayır'} |")
            L.append("\nGürültü etkisi (orijinal vs gürültülü F1, eşleştirilmiş Wilcoxon):\n")
            L.append("| Model | Orijinal | Gürültülü | Ort. düşüş | p | Anlamlı |")
            L.append("|---|---|---|---|---|---|")
            for r in stats["original_vs_noise"]:
                L.append(f"| {r['model']} | {r['mean_original']:.4f} | {r['mean_noise']:.4f} | {r['mean_drop']:+.4f} | "
                         f"{r['p_value']:.2e} | {'evet' if r['significant'] else 'hayır'} |")
        if "per_seed" in stats:
            L.append("McNemar testi (aynı zaman sıralı test satırları), Holm düzeltmeli p-değerleri; "
                     "her hücre: 5 seed içinde anlamlı çıkan seed sayısı ve medyan p (Holm):\n")
            pair_rows = defaultdict(list)
            for seed, rows in stats["per_seed"].items():
                for r in rows:
                    pair_rows[(r["model_1"], r["model_2"])].append(r)
            L.append("| Model 1 | Model 2 | Anlamlı seed | Medyan p (Holm) | Ort. b (1 doğru, 2 yanlış) | Ort. c (1 yanlış, 2 doğru) |")
            L.append("|---|---|---|---|---|---|")
            for (a, b), rows in pair_rows.items():
                L.append(f"| {a} | {b} | {sum(r['significant'] for r in rows)}/{len(rows)} | "
                         f"{np.median([r['p_holm'] for r in rows]):.2e} | "
                         f"{np.mean([r['a_correct_b_wrong'] for r in rows]):.1f} | "
                         f"{np.mean([r['a_wrong_b_correct'] for r in rows]):.1f} |")
    L.append("")
    return L


def _param_tables(sens) -> List[str]:
    L = ["### Otomata parametre duyarlılığı\n"]
    for ds, d in sens.items():
        for param in ["window_size", "alphabet_size"]:
            fixed = "alphabet_size" if param == "window_size" else "window_size"
            L.append(f"**{ds} — {param} değişiyor ({fixed} = {d['fixed'][fixed]})**\n")
            L.append(f"| {param} | F1 | Durum sayısı | Teorik üst sınır | Gözlenen geçiş | Geçiş yoğunluğu | Unseen satır oranı |")
            L.append("|---|---|---|---|---|---|---|")
            for r in d[param]:
                L.append(f"| {r[param]} | {r['f1_mean']:.4f} ± {r['f1_std']:.4f} | {r['states_mean']:.1f} | "
                         f"{r['theoretical_states']} | {r['transitions_mean']:.1f} | {r['density_mean']:.4f} | "
                         f"{r.get('unseen_rate_mean', float('nan')):.4f} |")
            L.append("")
    return L


def _cross_tables(recs) -> List[str]:
    """Rapor şablonu Tablo 3: train/test matrisi (F1 ve ROC-AUC, 5 seed ortalaması ± std)."""
    dss = list(dict.fromkeys(r["train_ds"] for r in recs))
    L = ["### Çapraz veri seti genellenebilirliği (Tablo 3)\n",
         "Tüm modeller ortak temsil olan z-normalize PC1 ile çalışır; satır = eğitim veri seti, "
         "sütun = test veri seti. Köşegen, aynı PC1 temsiliyle veri seti içi referanstır.\n"]
    for metric, label in (("f1", "F1"), ("roc_auc", "ROC-AUC")):
        L.append(f"**{label}**\n")
        L.append("| Model | Train / Test | " + " | ".join(dss) + " |")
        L.append("|---|---|" + "---|" * len(dss))
        for m in dict.fromkeys(r["model"] for r in recs):
            for tr in dss:
                cells = []
                for te in dss:
                    v = [r.get(metric) for r in recs if r["model"] == m and r["train_ds"] == tr and r["test_ds"] == te]
                    cells.append(_ms(v, 3))
                L.append(f"| {m} | Train: {tr} | " + " | ".join(cells) + " |")
        L.append("")
    return L


def _ablation_table(abl) -> List[str]:
    L = ["### SKAB otomata ablasyonu (5 seed × 5 fold)\n",
         "| Varyant | Deney başı kalibrasyon | Global ölçekleme | Durum önseli | F1 | ROC-AUC | PC1 açıklanan varyans | En büyük PC1 yükleri |",
         "|---|---|---|---|---|---|---|---|"]
    for name, v in abl.items():
        top = sorted(v["pc1_abs_loadings"].items(), key=lambda kv: -kv[1])[:3]
        L.append(f"| {name} | {'evet' if v['baseline'] else 'hayır'} | {'hayır' if v['scaler'] == 'none' else 'evet'} | "
                 f"{'evet' if v['prior'] else 'hayır'} | {v['f1_mean']:.4f} ± {v['f1_std']:.4f} | "
                 f"{v['roc_auc_mean']:.3f} ± {v['roc_auc_std']:.3f} | {v['pc1_explained_variance']:.3f} | "
                 + ", ".join(f"{k} ({w:.2f})" for k, w in top) + " |")
    L.append("")
    return L


# ---------------------------------------------------------------------- #
def _plots_and_explanations(name, records, art_file):
    models = _models(records)
    summ = _summary(records)
    plot_model_comparison({m: {sc: summ[m].get(sc, {}).get("f1", {}) for sc in config.experiment.scenarios}
                           for m in models}, f"{name}: model karşılaştırması (F1, ortalama ± std)",
                          RES(f"{name}_model_comparison.png"), baseline=_trivial_f1(records))
    levels, curves = _noise_curves(records)
    if levels:
        plot_noise_robustness(levels, {m: curves[m] for m in models if m in curves},
                              f"{name}: gürültü dayanıklılığı (modeller yeniden eğitilmeden)",
                              RES(f"{name}_noise_robustness.png"))
    if not os.path.exists(RES(art_file)):
        return
    with open(RES(art_file), "rb") as fh:
        art = pickle.load(fh)
    y = art["y_test"]
    preds = {"Automata": art["automata_pred"], **{m: d["pred"] for m, d in art["dl"].items()}}
    A = art["automata"]
    scores = {"Automata": A.anomaly_score(art["automata_prob"]), **{m: d["proba"] for m, d in art["dl"].items()}}
    tag = f"seed {config.experiment.plot_seed}" + ("" if name == "BATADAL" else f", fold {config.experiment.plot_fold + 1}")
    plot_confusion_grid(y, preds, f"{name}: confusion matrix ({tag})", RES(f"{name}_confusion_matrices.png"))
    if len(np.unique(y)) == 2:
        plot_roc_pr(y, scores, f"{name}: ROC ve PR eğrileri ({tag})", RES(f"{name}_roc_pr_curves.png"))
    plot_automata_state_diagram(A.get_transition_matrix(top_n=12), A.get_state_frequencies(),
                                f"{name}: otomata durum diyagramı", RES(f"{name}_automata_state_diagram.png"))
    plot_transition_heatmap(A.get_transition_matrix(top_n=20),
                            f"{name}: geçiş olasılığı ısı haritası (en sık 20 durum, MLE)",
                            RES(f"{name}_automata_heatmap.png"))
    # zaman çizelgesi (ilk test segmenti / BATADAL tüm test)
    seg = art["seg_test"]
    first = seg == seg[0]
    plot_timeline(art["z_test"][first], y[first], art["automata_prob"][first], A.threshold,
                  {m: d["proba"][first] for m, d in art["dl"].items()},
                  f"{name}: test zaman çizelgesi ({tag})", RES(f"{name}_timeline.png"))

    # açıklama örnekleri
    sc_list = art["automata_scores"]
    examples, summary = [], {"total_windows": 0, "anomaly_windows": 0, "unseen_windows": 0}
    for sc in sc_list:
        summary["total_windows"] += len(sc.patterns)
        summary["anomaly_windows"] += int(np.sum(sc.pattern_path_prob <= A.threshold))
        summary["unseen_windows"] += int(sum(s == "unseen" for s in sc.status))
    sc = sc_list[0]
    probs = sc.pattern_path_prob
    picks = []
    unseen_idx = [j for j, s in enumerate(sc.status) if s == "unseen" and j > 0]
    if unseen_idx:
        picks.append(("unseen pattern (Levenshtein eşlemesi)", unseen_idx[0]))
    anom = np.where(probs <= A.threshold)[0]
    if len(anom):
        picks.append(("en düşük olasılıklı yol", int(np.argmin(probs[1:]) + 1)))
    normal = np.where(probs > A.threshold)[0]
    if len(normal):
        picks.append(("yüksek olasılıklı (normal) yol", int(normal[len(normal) // 2])))
    for label, j in picks[: config.automata.n_example_explanations]:
        e = A.explain(sc, j)
        e["example"] = label
        e["counterfactual"] = A.counterfactual(sc, j)
        examples.append(e)
    with open(RES(f"{name}_explanations.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "threshold": A.threshold, "examples": examples}, fh, indent=2,
                  ensure_ascii=False)


def build_report() -> None:
    os.makedirs(config.experiment.results_dir, exist_ok=True)
    stats = _load("statistical_tests.json") or {}
    md = ["# Otomatik üretilmiş sonuç tabloları\n"]
    summary = {}
    for name, fname, art in [("SKAB", "skab_results.json", "skab_artifacts.pkl"),
                             ("BATADAL", "batadal_results.json", "batadal_artifacts.pkl")]:
        recs = _load(fname)
        if not recs:
            continue
        summary[name] = {"summary": _summary(recs), "trivial_all_anomaly_f1": _trivial_f1(recs)}
        md += [f"## {name}\n"] + _tables(name, recs, stats.get(name))
        _plots_and_explanations(name, recs, art)
    sens = _load("param_sensitivity.json")
    if sens:
        md += _param_tables(sens)
        plot_parameter_sensitivity(sens, RES("param_sensitivity.png"))
        summary["param_sensitivity"] = sens
    cross = _load("cross_dataset_results.json")
    if cross:
        md += _cross_tables(cross)
        summary["cross_dataset"] = cross
    abl = _load("automata_ablation.json")
    if abl:
        md += _ablation_table(abl)
        summary["automata_ablation"] = abl
    with open(RES("summary_tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    with open(RES("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=float)
    print(f"Rapor tabloları: {RES('summary_tables.md')}")


if __name__ == "__main__":
    build_report()

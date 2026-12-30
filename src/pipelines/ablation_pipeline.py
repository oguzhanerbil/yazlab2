"""
Otomata Ablasyonu (yalnızca SKAB, yalnızca otomata — ucuz).

Amaç: SKAB'da otomatanın performansını sınırlayan etkenleri ayrıştırmak.
  A_strict          : ana protokol (global StandardScaler + PCA, train'de fit)
  B_baseline        : + her deney kendi normal başlangıcına göre z-skorlanır
  C_baseline_noscale: B, ama ardından global ölçekleme yok (PCA baseline birimlerinde)
  D_C_plus_prior    : C + durum önseli pi(S) (ortak dizi olasılığı)
Her varyant için 5 seed x 5 fold test F1 / ROC-AUC ve PC1 yükleri raporlanır.
"""

import json
import os
from copy import deepcopy

import numpy as np

from configs import config
from src.data import Preprocessor, SKABLoader, baseline_calibrate, segment_ids_from_groups
from src.evaluation import compute_metrics, inner_group_validation_split, skab_kfold_splits
from src.pipelines.experiment_core import fit_automata, score_automata
from src.utils import get_logger

logger = get_logger("Ablation")

VARIANTS = {
    "A_strict": {"baseline": False, "scaler": None, "prior": False},
    "B_baseline": {"baseline": True, "scaler": None, "prior": False},
    "C_baseline_noscale": {"baseline": True, "scaler": "none", "prior": False},
    "D_C_plus_prior": {"baseline": True, "scaler": "none", "prior": True},
}


def run_automata_ablation() -> dict:
    loader = SKABLoader(config.data)
    df = loader.load()
    X, y = loader.get_features_and_target(df)
    groups = loader.get_groups(df).values
    seg = segment_ids_from_groups(groups)
    y = y.values
    Xb = baseline_calibrate(X, groups, config.data.skab_baseline_rows)
    out = {}
    for name, v in VARIANTS.items():
        Xuse = Xb if v["baseline"] else X
        p_cfg = deepcopy(config.preprocessing)
        if v["scaler"]:
            p_cfg.scaler_type = v["scaler"]
        a_cfg = deepcopy(config.automata)
        a_cfg.include_state_prior = v["prior"]
        f1s, aucs, loadings, evr = [], [], [], []
        for seed in config.experiment.random_seeds:
            for fold, (tr, te) in enumerate(skab_kfold_splits(X.values, y, groups, config.data.skab_n_splits, seed)):
                itr, iv = inner_group_validation_split(tr, groups, config.data.skab_inner_val_ratio, seed + fold)
                prep = Preprocessor(p_cfg).fit(Xuse.iloc[itr])
                z = lambda idx: prep.to_pc1(prep.transform(Xuse.iloc[idx]))
                A = fit_automata(a_cfg, z(itr), y[itr], seg[itr], z(iv), y[iv], seg[iv])
                prob, pred, _, _ = score_automata(A, z(te), seg[te])
                m = compute_metrics(y[te], pred, A.anomaly_score(prob))
                f1s.append(m["f1"]); aucs.append(m.get("roc_auc", np.nan))
                loadings.append(np.abs(prep._pca.components_[0]))
                evr.append(prep.explained_variance_ratio()[0])
        load = dict(zip(prep.feature_names, np.round(np.mean(loadings, axis=0), 3).tolist()))
        out[name] = {**v, "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                     "roc_auc_mean": float(np.nanmean(aucs)), "roc_auc_std": float(np.nanstd(aucs)),
                     "pc1_explained_variance": float(np.mean(evr)), "pc1_abs_loadings": load, "n_runs": len(f1s)}
        logger.info(f"{name:20s} F1={out[name]['f1_mean']:.4f}±{out[name]['f1_std']:.4f} "
                    f"AUC={out[name]['roc_auc_mean']:.3f} PC1 var={out[name]['pc1_explained_variance']:.3f}")
    path = os.path.join(config.experiment.results_dir, "automata_ablation.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    return out


if __name__ == "__main__":
    run_automata_ablation()

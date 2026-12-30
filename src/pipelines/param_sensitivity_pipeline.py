"""
Parametre Duyarlılık Analizi (yalnızca otomata).

İki aşamalı tasarım (yönerge VII-A):
  a) Sabit: window_size = config.automata.window_size, alphabet_size = config.automata.alphabet_size
  b) Varyasyon: window_size ∈ config.automata.window_sizes (alfabe sabit),
                alphabet_size ∈ config.automata.alphabet_sizes (pencere sabit)

Her konfigürasyon için F1, durum sayısı, gözlenen geçiş sayısı ve geçiş yoğunluğu
raporlanır. SKAB'da tüm seed x fold bölmeleri, BATADAL'da zaman sıralı bölme kullanılır.
Ön işleme her bölme için bir kez yapılır (train'de fit).
"""

import json
import os
from copy import deepcopy
from typing import Dict, List

import numpy as np

from configs import config
from src.data import BATADALLoader, Preprocessor, SKABLoader, segment_ids_from_groups
from src.evaluation import compute_metrics, inner_group_validation_split, skab_kfold_splits
from src.pipelines.experiment_core import fit_automata, score_automata
from src.utils import get_logger

logger = get_logger("ParamSensitivity")


def _prepared_splits(dataset: str) -> List[dict]:
    """Her bölme için z-normalize PC1 serileri (train'de fit edilmiş)."""
    cfg = config
    out = []
    if dataset == "SKAB":
        loader = SKABLoader(cfg.data)
        df = loader.load()
        X, y = loader.get_features_and_target(df)
        groups = loader.get_groups(df).values
        seg = segment_ids_from_groups(groups)
        y = y.values
        for seed in cfg.experiment.random_seeds:
            for fold, (tr, te) in enumerate(skab_kfold_splits(X.values, y, groups, cfg.data.skab_n_splits, seed)):
                in_tr, in_val = inner_group_validation_split(tr, groups, cfg.data.skab_inner_val_ratio, seed + fold)
                prep = Preprocessor(cfg.preprocessing).fit(X.iloc[in_tr])
                z = lambda idx: prep.to_pc1(prep.transform(X.iloc[idx]))
                out.append({"seed": seed, "fold": fold,
                            "tr": (z(in_tr), y[in_tr], seg[in_tr]),
                            "val": (z(in_val), y[in_val], seg[in_val]),
                            "te": (z(te), y[te], seg[te])})
    else:
        loader = BATADALLoader(cfg.data)
        df = loader.load()
        parts = [loader.get_features_and_target(d) for d in loader.temporal_split(df)]
        prep = Preprocessor(cfg.preprocessing).fit(parts[0][0])
        packs = [(prep.to_pc1(prep.transform(Xp)), yp.values, np.zeros(len(yp), dtype=int)) for Xp, yp in parts]
        out.append({"seed": None, "fold": None, "tr": packs[0], "val": packs[1], "te": packs[2]})
    return out


def _evaluate(splits: List[dict], window_size: int, alphabet_size: int) -> Dict[str, float]:
    cfg_a = deepcopy(config.automata)
    cfg_a.window_size, cfg_a.alphabet_size = window_size, alphabet_size
    f1s, states, trans, dens, unseen = [], [], [], [], []
    for sp in splits:
        automata = fit_automata(cfg_a, *sp["tr"], *sp["val"])
        z_te, y_te, seg_te = sp["te"]
        _, pred, unseen_mask, _ = score_automata(automata, z_te, seg_te)
        unseen.append(float(unseen_mask.mean()))
        f1s.append(compute_metrics(y_te, pred)["f1"])
        states.append(automata.get_state_count())
        trans.append(automata.get_transition_count())
        dens.append(automata.get_transition_density())
    return {
        "window_size": window_size, "alphabet_size": alphabet_size,
        "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
        "states_mean": float(np.mean(states)), "states_std": float(np.std(states)),
        "transitions_mean": float(np.mean(trans)), "transitions_std": float(np.std(trans)),
        "density_mean": float(np.mean(dens)), "density_std": float(np.std(dens)),
        "unseen_rate_mean": float(np.mean(unseen)), "unseen_rate_std": float(np.std(unseen)),
        "n_runs": len(splits), "theoretical_states": alphabet_size ** window_size,
    }


def run_parameter_sensitivity(datasets=("SKAB", "BATADAL")) -> dict:
    if isinstance(datasets, str):
        datasets = (datasets,)
    a_cfg = config.automata
    results = {}
    for ds in datasets:
        logger.info(f"=== Parametre Duyarlılık Analizi: {ds} ===")
        splits = _prepared_splits(ds.upper())
        ws = [_evaluate(splits, w, a_cfg.alphabet_size) for w in a_cfg.window_sizes]
        for r in ws:
            logger.info(f"w={r['window_size']} a={r['alphabet_size']}: F1={r['f1_mean']:.4f}±{r['f1_std']:.4f} "
                        f"states={r['states_mean']:.1f} trans={r['transitions_mean']:.1f}")
        al = [_evaluate(splits, a_cfg.window_size, a) for a in a_cfg.alphabet_sizes]
        for r in al:
            logger.info(f"w={r['window_size']} a={r['alphabet_size']}: F1={r['f1_mean']:.4f}±{r['f1_std']:.4f} "
                        f"states={r['states_mean']:.1f} trans={r['transitions_mean']:.1f}")
        results[ds.upper()] = {"window_size": ws, "alphabet_size": al,
                               "fixed": {"window_size": a_cfg.window_size, "alphabet_size": a_cfg.alphabet_size}}

    path = os.path.join(config.experiment.results_dir, "param_sensitivity.json")
    existing = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            try:
                existing = json.load(fh)
            except json.JSONDecodeError:
                existing = {}
            if not isinstance(existing, dict):
                existing = {}
    existing.update(results)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2, ensure_ascii=False)
    logger.info(f"Parametre analizi kaydedildi: {path}")
    return existing


if __name__ == "__main__":
    run_parameter_sensitivity()

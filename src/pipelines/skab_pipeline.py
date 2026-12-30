"""
SKAB Deney Pipeline'ı.

Protokol:
  - 5 seed x StratifiedGroupKFold(5) (grup = source_file, shuffle seed'e bağlı)
  - Her fold'da train dosyalarının bir kısmı (dosya bazlı) iç doğrulamaya ayrılır:
    early stopping, DL eşiği ve otomata eşiği burada seçilir; test fold'una dokunulmaz.
  - Sonuçlar fold bazında ve seed x fold ortalaması ± std olarak raporlanır.
"""

import json
import os
import pickle

import numpy as np

from configs import config
from src.data import SKABLoader, segment_ids_from_groups
from src.evaluation import inner_group_validation_split, skab_kfold_splits
from src.pipelines.experiment_core import SplitData, run_split
from src.utils import ExperimentLogger, get_logger

logger = get_logger("SKAB_Pipeline")


def run_skab_experiment(models=None) -> list:
    cfg = config
    exp_logger = ExperimentLogger(cfg.experiment.results_dir)
    logger.info("=== SKAB Deneyi Başlıyor ===")

    loader = SKABLoader(cfg.data)
    df = loader.load()
    X_all, y_all = loader.get_features_and_target(df)
    groups = loader.get_groups(df).values
    seg_all = segment_ids_from_groups(groups)
    y_arr = y_all.values
    logger.info(f"SKAB: {X_all.shape}, dosya: {len(np.unique(groups))}, anomali oranı: {y_arr.mean():.3f}, "
                f"özellikler: {list(X_all.columns)}")

    all_records, artifacts = [], None
    for seed in cfg.experiment.random_seeds:
        for fold, (tr_idx, te_idx) in enumerate(
            skab_kfold_splits(X_all.values, y_arr, groups, cfg.data.skab_n_splits, seed)
        ):
            in_tr, in_val = inner_group_validation_split(tr_idx, groups, cfg.data.skab_inner_val_ratio, seed + fold)
            logger.info(f"Seed {seed} | Fold {fold + 1}/{cfg.data.skab_n_splits} | "
                        f"train dosya={len(set(groups[in_tr]))} val={len(set(groups[in_val]))} "
                        f"test={sorted(set(groups[te_idx]))}")
            split = SplitData(
                X_train=X_all.iloc[in_tr], y_train=y_arr[in_tr], seg_train=seg_all[in_tr],
                X_val=X_all.iloc[in_val], y_val=y_arr[in_val], seg_val=seg_all[in_val],
                X_test=X_all.iloc[te_idx], y_test=y_arr[te_idx], seg_test=seg_all[te_idx],
            )
            want_art = seed == cfg.experiment.plot_seed and fold == cfg.experiment.plot_fold
            records, _, art = run_split(split, seed, cfg, models=models, collect_artifacts=want_art)
            for r in records:
                r.update({"dataset": "SKAB", "seed": seed, "fold": fold,
                          "test_files": sorted(set(groups[te_idx]))})
                exp_logger.log(r)
            all_records.extend(records)
            if want_art:
                artifacts = art

    path = exp_logger.save("skab_results.json")
    logger.info(f"SKAB sonuçları kaydedildi: {path}")
    if artifacts is not None:
        with open(os.path.join(cfg.experiment.results_dir, "skab_artifacts.pkl"), "wb") as fh:
            pickle.dump(artifacts, fh)
    _print_summary(all_records, "SKAB")
    return all_records


def _print_summary(records, name):
    print("\n" + "=" * 72)
    print(f"{name} SONUÇ ÖZETİ (F1 anomali sınıfı, ortalama ± std)")
    print("=" * 72)
    models = [m for m in dict.fromkeys(r["model"] for r in records) if not m.startswith("_")]
    for m in models:
        for sc in config.experiment.scenarios:
            vals = [r["f1"] for r in records if r["model"] == m and r["scenario"] == sc and "f1" in r]
            if vals:
                print(f"{m:10s} | {sc:8s} | F1 = {np.mean(vals):.4f} ± {np.std(vals):.4f}  (n={len(vals)})")


if __name__ == "__main__":
    run_skab_experiment()

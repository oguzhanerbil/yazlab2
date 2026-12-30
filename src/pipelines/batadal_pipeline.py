"""
BATADAL Deney Pipeline'ı.

Protokol:
  - Training Dataset 2, zaman sıralı %60 train / %20 doğrulama / %20 test
  - 5 seed (DL ağırlık başlatma / karıştırma ve gürültü üretimi seed'e bağlıdır;
    otomata deterministiktir, sonucu seed'den bağımsızdır)
  - Zaman sıralı test kümesindeki sonuçlar seed bazında ayrıca kaydedilir;
    test tahminleri McNemar testi için saklanır.
"""

import os
import pickle

import numpy as np

from configs import config
from src.data import BATADALLoader
from src.pipelines.experiment_core import SplitData, run_split
from src.pipelines.skab_pipeline import _print_summary
from src.utils import ExperimentLogger, get_logger

logger = get_logger("BATADAL_Pipeline")


def run_batadal_experiment(models=None) -> list:
    cfg = config
    exp_logger = ExperimentLogger(cfg.experiment.results_dir)
    logger.info("=== BATADAL Deneyi Başlıyor ===")

    loader = BATADALLoader(cfg.data)
    df = loader.load()
    train_df, val_df, test_df = loader.temporal_split(df)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = (
        loader.get_features_and_target(d) for d in (train_df, val_df, test_df)
    )
    tcol = cfg.data.batadal_time_col
    logger.info(f"BATADAL: {df.shape}, etiket sütunu: {cfg.data.batadal_target_col}, "
                f"oran train/val/test = {y_tr.mean():.3f}/{y_val.mean():.3f}/{y_te.mean():.3f}")
    logger.info(f"Zaman aralıkları: train {train_df[tcol].min()} → {train_df[tcol].max()}, "
                f"val {val_df[tcol].min()} → {val_df[tcol].max()}, test {test_df[tcol].min()} → {test_df[tcol].max()}")

    split = SplitData(
        X_train=X_tr, y_train=y_tr.values, seg_train=np.zeros(len(y_tr), dtype=int),
        X_val=X_val, y_val=y_val.values, seg_val=np.zeros(len(y_val), dtype=int),
        X_test=X_te, y_test=y_te.values, seg_test=np.zeros(len(y_te), dtype=int),
    )

    all_records, all_preds, artifacts = [], {}, None
    for seed in cfg.experiment.random_seeds:
        logger.info(f"Seed {seed}")
        want_art = seed == cfg.experiment.plot_seed
        records, preds, art = run_split(split, seed, cfg, models=models, collect_artifacts=want_art)
        for r in records:
            r.update({"dataset": "BATADAL", "seed": seed, "fold": None})
            exp_logger.log(r)
        all_records.extend(records)
        all_preds[seed] = preds
        if want_art:
            artifacts = art

    path = exp_logger.save("batadal_results.json")
    logger.info(f"BATADAL sonuçları kaydedildi: {path}")
    out_dir = cfg.experiment.results_dir
    np.savez_compressed(
        os.path.join(out_dir, "batadal_test_predictions.npz"),
        y_test=y_te.values,
        time=test_df[tcol].astype(str).values,
        **{f"{seed}__{m}": p for seed, d in all_preds.items() for m, p in d.items()},
    )
    if artifacts is not None:
        artifacts["time_test"] = test_df[tcol].values
        with open(os.path.join(out_dir, "batadal_artifacts.pkl"), "wb") as fh:
            pickle.dump(artifacts, fh)
    _print_summary(all_records, "BATADAL")
    return all_records


if __name__ == "__main__":
    run_batadal_experiment()

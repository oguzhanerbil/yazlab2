"""
Çapraz veri seti (cross-dataset) genellenebilirlik deneyi (rapor şablonu, Tablo 3).

SKAB (8 sensör) ve BATADAL (36 sensör) aynı özellik uzayını paylaşmaz. Bu yüzden bu deneyde
TÜM modeller iki veri setinde de tanımlı olan ortak, tek boyutlu temsili kullanır:
z-normalize PC1 dizisi.

Protokol:
  - Her veri setinin PC1'i, o veri setinin KENDİ train bölümünde fit edilen scaler + PCA ile
    üretilir (etiket kullanılmaz; yalnızca ölçek uyumu sağlanır).
  - Model kaynak (source) veri setinin train bölümünde eğitilir; early stopping ve eşik kaynak
    doğrulama kümesinde seçilir. Değerlendirme hedef (target) veri setinin test bölümünde yapılır.
    Hedef etiketleri yalnızca metrik hesabında kullanılır.
  - Köşegen (source == target), aynı PC1 temsiliyle veri seti içi referanstır. Ana tablolardaki
    DL sonuçlarından farklıdır, çünkü orada DL tüm sensörleri görür.
  - SKAB bölmesi: her seed için StratifiedGroupKFold'un `plot_fold` numaralı fold'u (seed'e göre
    farklı dosyalar) + dosya bazlı iç doğrulama. BATADAL: zaman sıralı 60/20/20.
  - Not: PCA bileşeninin işareti her veri setinde ayrı belirlenir; anlamsal hizalama garanti değildir.
"""

import time
from typing import Dict, List

import numpy as np

from configs import config
from src.data import BATADALLoader, Preprocessor, SKABLoader, segment_ids_from_groups
from src.evaluation import compute_metrics, inner_group_validation_split, skab_kfold_splits
from src.models import build_sequences, create_model
from src.pipelines.experiment_core import SplitData, fit_automata, score_automata
from src.utils import ExperimentLogger, get_logger

logger = get_logger("CrossDataset")


def _skab_split(cfg, seed: int) -> SplitData:
    loader = SKABLoader(cfg.data)
    df = loader.load()
    X, y = loader.get_features_and_target(df)
    groups = loader.get_groups(df).values
    seg = segment_ids_from_groups(groups)
    y = y.values
    folds = list(skab_kfold_splits(X.values, y, groups, cfg.data.skab_n_splits, seed))
    fold = cfg.experiment.plot_fold
    tr_idx, te_idx = folds[fold]
    in_tr, in_val = inner_group_validation_split(tr_idx, groups, cfg.data.skab_inner_val_ratio, seed + fold)
    return SplitData(X.iloc[in_tr], y[in_tr], seg[in_tr], X.iloc[in_val], y[in_val], seg[in_val],
                     X.iloc[te_idx], y[te_idx], seg[te_idx])


def _batadal_split(cfg) -> SplitData:
    loader = BATADALLoader(cfg.data)
    tr, va, te = loader.temporal_split(loader.load())
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (loader.get_features_and_target(d) for d in (tr, va, te))
    z = lambda n: np.zeros(n, dtype=int)  # noqa: E731  (tek segment)
    return SplitData(X_tr, y_tr.values, z(len(y_tr)), X_va, y_va.values, z(len(y_va)),
                     X_te, y_te.values, z(len(y_te)))


def _pc1_view(split: SplitData, cfg) -> Dict[str, np.ndarray]:
    """Veri setinin kendi train'inde fit edilen ön işleme ile PC1 (z) dizileri."""
    prep = Preprocessor(cfg.preprocessing).fit(split.X_train)
    out = {}
    for part, X in (("train", split.X_train), ("val", split.X_val), ("test", split.X_test)):
        out[part] = prep.to_pc1(prep.transform(X))
    return out


def run_cross_dataset_experiment(models: List[str] = None) -> list:
    cfg = config
    models = models if models is not None else cfg.deep_learning.models
    seq_len = cfg.deep_learning.sequence_length
    exp_logger = ExperimentLogger(cfg.experiment.results_dir)
    logger.info("=== Çapraz veri seti (cross-dataset) deneyi başlıyor ===")

    bat = _batadal_split(cfg)
    bat_z = _pc1_view(bat, cfg)
    records = []
    for seed in cfg.experiment.random_seeds:
        sk = _skab_split(cfg, seed)
        data = {"SKAB": (sk, _pc1_view(sk, cfg)), "BATADAL": (bat, bat_z)}
        for src_name, (src, zs) in data.items():
            # ---- Otomata (kaynakta eğit + kaynak doğrulamada eşik) ----
            t0 = time.time()
            automata = fit_automata(cfg.automata, zs["train"], src.y_train, src.seg_train,
                                    zs["val"], src.y_val, src.seg_val)
            tt = time.time() - t0
            for tgt_name, (tgt, zt) in data.items():
                prob, pred, unseen, _ = score_automata(automata, zt["test"], tgt.seg_test)
                m = compute_metrics(tgt.y_test, pred, automata.anomaly_score(prob))
                records.append({"model": "Automata", "train_ds": src_name, "test_ds": tgt_name, "seed": seed,
                                "train_time_s": round(tt, 4), "unseen_row_rate": round(float(unseen.mean()), 6),
                                **m})
            # ---- DL (yalnızca PC1 girdisi) ----
            Xtr, _ = build_sequences(zs["train"][:, None], None, seq_len, src.seg_train)
            Xva, _ = build_sequences(zs["val"][:, None], None, seq_len, src.seg_val)
            for name in models:
                model = create_model(name, cfg.deep_learning)
                model.build((seq_len, 1), seed=seed)
                t0 = time.time()
                model.fit(Xtr, src.y_train, Xva, src.y_val)
                tt = time.time() - t0
                model.calibrate_threshold(Xva, src.y_val)
                for tgt_name, (tgt, zt) in data.items():
                    Xte, _ = build_sequences(zt["test"][:, None], None, seq_len, tgt.seg_test)
                    proba = model.predict_proba(Xte)
                    m = compute_metrics(tgt.y_test, (proba >= model.threshold).astype(int), proba)
                    records.append({"model": name, "train_ds": src_name, "test_ds": tgt_name, "seed": seed,
                                    "train_time_s": round(tt, 2), **m})
            done = [r for r in records if r["seed"] == seed and r["train_ds"] == src_name]
            logger.info(f"Seed {seed} | train={src_name}: " + ", ".join(
                f"{r['model']}->{r['test_ds']} F1={r['f1']:.3f}" for r in done))
    for r in records:
        r["dataset"] = "cross"
        exp_logger.log(r)
    path = exp_logger.save("cross_dataset_results.json")
    logger.info(f"Cross-dataset sonuçları kaydedildi: {path}")
    return records


if __name__ == "__main__":
    run_cross_dataset_experiment()

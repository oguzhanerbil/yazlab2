"""
SKAB Deney Pipeline'ı.
GroupKFold / StratifiedGroupKFold tabanlı çapraz doğrulama.
5 random seed ile tekrarlanır.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

# Proje kökünü path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import config
from src.data import SKABLoader, Preprocessor, add_gaussian_noise
from src.automata import ProbabilisticAutomata
from src.models import ModelFactory, build_sequences
from src.evaluation import (
    compute_metrics,
    aggregate_seed_results,
    skab_kfold_splits,
)
from src.explainability import ExplainabilityEngine
from src.utils import get_logger, ExperimentLogger, plot_confusion_matrix, plot_transition_heatmap

logger = get_logger("SKAB_Pipeline")


def run_automata_skab(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scenario: str = "original",
    noise_std: float = 0.1,
    seed: int = 42,
) -> dict:
    """Tek bir fold için otomata modelini eğitir ve değerlendirir."""
    cfg = config.automata

    if scenario == "noise":
        X_test_in = add_gaussian_noise(X_test, std=noise_std, seed=seed)
    else:
        X_test_in = X_test

    # Tek boyutlu PCA çıktısını düzleştir
    train_series = X_train.flatten()
    test_series = X_test_in.flatten()

    automata = ProbabilisticAutomata(cfg)
    automata.fit(train_series)

    predictions, explanations = automata.predict(test_series)

    # Correct alignment: shift target labels by window_size - 1 + path_length
    offset = cfg.window_size - 1 + getattr(cfg, "path_length", 2)
    y_true = y_test[offset:]
    y_pred = predictions
    min_len = min(len(y_pred), len(y_true))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    metrics = compute_metrics(y_true, y_pred)
    metrics["n_states"] = automata.get_state_count()
    metrics["n_transitions"] = automata.get_transition_density()

    return metrics, automata, explanations


def run_dl_model_skab(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    scenario: str = "original",
    noise_std: float = 0.1,
) -> dict:
    """Tek bir fold için derin öğrenme modelini eğitir ve değerlendirir."""
    dl_cfg = config.deep_learning
    seq_len = dl_cfg.sequence_length

    if scenario == "noise":
        X_test_in = add_gaussian_noise(X_test, std=noise_std, seed=seed)
    else:
        X_test_in = X_test

    # Sekans oluştur
    try:
        X_tr_seq, y_tr_seq = build_sequences(X_train, y_train, seq_len)
        X_val_seq, y_val_seq = build_sequences(X_val, y_val, seq_len)
        X_te_seq, y_te_seq = build_sequences(X_test_in, y_test, seq_len)
    except ValueError as e:
        logger.warning(f"Sekans oluşturulamadı (fold çok kısa?): {e}")
        return {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}

    model = ModelFactory.create(model_name, dl_cfg)
    input_shape = (X_tr_seq.shape[1], X_tr_seq.shape[2])
    model.build(input_shape, seed=seed)

    # Class weights for imbalance mitigation
    neg_count = np.sum(y_tr_seq == 0)
    pos_count = np.sum(y_tr_seq == 1)
    total = len(y_tr_seq)
    class_weight = {
        0: (total / (2.0 * neg_count)) if neg_count > 0 else 1.0,
        1: (total / (2.0 * pos_count)) if pos_count > 0 else 1.0
    }

    t0 = time.time()
    model.fit(X_tr_seq, y_tr_seq, X_val_seq, y_val_seq, class_weight=class_weight)
    train_time = time.time() - t0

    t1 = time.time()
    y_pred = model.predict(X_te_seq)
    y_proba = model.predict_proba(X_te_seq)
    infer_time = time.time() - t1

    metrics = compute_metrics(y_te_seq, y_pred, y_proba)
    metrics["train_time_s"] = round(train_time, 2)
    metrics["infer_time_s"] = round(infer_time, 4)
    return metrics


def run_single_dl_fold_seed(
    model_name: str,
    seed: int,
    fold_idx: int,
    X_raw_val: np.ndarray,
    y_raw_val: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    noise_std: float,
) -> dict:
    """Tek bir seed ve fold için DL modelini eğitip değerlendirir (Multiprocessing uyumlu)."""
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from configs import config
    from src.data import Preprocessor
    
    # CPU thread sayısını sınırla ki context switching overhead olmasın
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    X_tr = X_raw_val[train_idx]
    X_te = X_raw_val[test_idx]
    y_tr = y_raw_val[train_idx]
    y_te = y_raw_val[test_idx]

    # Val için son %20 of train
    val_split = int(len(X_tr) * 0.8)
    X_val = X_tr[val_split:]
    y_val = y_tr[val_split:]
    X_tr2 = X_tr[:val_split]
    y_tr2 = y_tr[:val_split]

    from copy import deepcopy
    dl_prep_cfg = deepcopy(config.preprocessing)
    dl_prep_cfg.pca_n_components = None  # Disable PCA for DL models to retain full features!
    prep = Preprocessor(dl_prep_cfg)
    
    X_tr2_p = prep.fit_transform(pd.DataFrame(X_tr2))
    X_val_p = prep.transform(pd.DataFrame(X_val))
    X_te_p = prep.transform(pd.DataFrame(X_te))

    fold_results = {}
    for scenario in ["original", "noise"]:
        metrics = run_dl_model_skab(
            model_name,
            X_tr2_p, y_tr2,
            X_val_p, y_val,
            X_te_p, y_te,
            seed=seed,
            scenario=scenario,
            noise_std=noise_std,
        )
        metrics["seed"] = seed
        metrics["fold"] = fold_idx
        metrics["scenario"] = scenario
        fold_results[scenario] = metrics
        
    return fold_results


def run_skab_experiment() -> None:
    exp_cfg = config.experiment
    exp_logger = ExperimentLogger(exp_cfg.results_dir)

    logger.info("=== SKAB Deneyi Başlıyor ===")

    # Veri yükle
    loader = SKABLoader(config.data)
    df = loader.load()
    X_raw, y_raw = loader.get_features_and_target(df)
    groups = loader.get_groups(df)

    logger.info(f"SKAB veri yüklendi: {X_raw.shape}, anomali oranı: {y_raw.mean():.3f}")

    # Scenarios
    scenarios = ["original", "noise", "unseen"]
    all_results = {}

    # Automata deneyi
    model_name = "Automata"
    all_results[model_name] = {sc: [] for sc in scenarios}

    for seed in exp_cfg.random_seeds:
        logger.info(f"Automata Deneyi | Seed: {seed} başlatılıyor...")
        np.random.seed(seed)
        for fold_idx, (train_idx, test_idx) in enumerate(
            skab_kfold_splits(X_raw.values, y_raw.values, groups, n_splits=5)
        ):
            logger.info(f"Automata | Seed: {seed} | Fold: {fold_idx + 1}/5 çalıştırılıyor...")
            X_tr = X_raw.values[train_idx]
            X_te = X_raw.values[test_idx]
            y_tr = y_raw.values[train_idx]
            y_te = y_raw.values[test_idx]

            # Preprocessor (leakage önle)
            prep = Preprocessor(config.preprocessing)
            X_tr_p = prep.fit_transform(pd.DataFrame(X_tr))
            X_te_p = prep.transform(pd.DataFrame(X_te))

            for scenario in ["original", "noise"]:
                metrics, automata, explanations = run_automata_skab(
                    X_tr_p, X_te_p, y_te, scenario=scenario,
                    noise_std=exp_cfg.noise_std, seed=seed
                )
                metrics["seed"] = seed
                metrics["fold"] = fold_idx
                all_results[model_name][scenario].append(metrics)

            # Unseen senaryosu: test verisinin SAX sözlüğü dışı pattern'ları
            metrics_unseen = {"seed": seed, "fold": fold_idx, **metrics}
            metrics_unseen["det_rate"] = metrics.get("recall", 0)
            metrics_unseen["map_acc"] = round(
                sum(1 for e in explanations if e["status"] == "seen") / max(len(explanations), 1), 4
            )
            all_results[model_name]["unseen"].append(metrics_unseen)

            exp_logger.log({
                "experiment": "SKAB",
                "model": model_name,
                "seed": seed,
                "fold": fold_idx,
                "metrics": metrics,
            })

    # DL modelleri
    from joblib import Parallel, delayed
    for model_name in ["LSTM", "GRU", "1D-CNN"]:
        all_results[model_name] = {sc: [] for sc in scenarios}
        logger.info(f"Derin Öğrenme Modeli: {model_name} deneyi başlatılıyor (paralel 25 folds)...")
        
        # Flatten all seed + fold tasks
        tasks = []
        for seed in exp_cfg.random_seeds:
            np.random.seed(seed)
            splits = list(skab_kfold_splits(X_raw.values, y_raw.values, groups, n_splits=5))
            for fold_idx, (train_idx, test_idx) in enumerate(splits):
                tasks.append((seed, fold_idx, train_idx, test_idx))
                
        results_parallel = Parallel(n_jobs=8)(
            delayed(run_single_dl_fold_seed)(
                model_name, seed, fold_idx, X_raw.values, y_raw.values, train_idx, test_idx, exp_cfg.noise_std
            )
            for seed, fold_idx, train_idx, test_idx in tasks
        )
        
        for fold_res in results_parallel:
            if not fold_res:
                continue
            for scenario in ["original", "noise"]:
                if scenario in fold_res:
                    metrics = fold_res[scenario]
                    all_results[model_name][scenario].append(metrics)
                    
        # Log metrics for original scenarios
        for fold_res in results_parallel:
            if not fold_res or "original" not in fold_res:
                continue
            metrics = fold_res["original"]
            exp_logger.log({
                "experiment": "SKAB",
                "model": model_name,
                "seed": metrics["seed"],
                "fold": metrics["fold"],
                "scenario": "original",
                "metrics": metrics,
            })

    # Sonuçları kaydet
    log_path = exp_logger.save("skab_results.json")
    logger.info(f"Sonuçlar kaydedildi: {log_path}")

    # Özet tablo
    print("\n" + "=" * 70)
    print("SKAB SONUÇ ÖZETİ (Ortalama F1 ± Std)")
    print("=" * 70)
    for model, scenario_data in all_results.items():
        for scenario, results in scenario_data.items():
            if not results:
                continue
            f1_values = [r.get("f1", 0) for r in results]
            print(
                f"{model:12s} | {scenario:8s} | "
                f"F1 = {np.mean(f1_values):.4f} ± {np.std(f1_values):.4f}"
            )

    return all_results


if __name__ == "__main__":
    run_skab_experiment()

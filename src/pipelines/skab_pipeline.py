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

    # Etiket boyutunu hizala
    min_len = min(len(predictions), len(y_test))
    y_true = y_test[:min_len]
    y_pred = predictions[:min_len]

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

    t0 = time.time()
    model.fit(X_tr_seq, y_tr_seq, X_val_seq, y_val_seq)
    train_time = time.time() - t0

    t1 = time.time()
    y_pred = model.predict(X_te_seq)
    y_proba = model.predict_proba(X_te_seq)
    infer_time = time.time() - t1

    metrics = compute_metrics(y_te_seq, y_pred, y_proba)
    metrics["train_time_s"] = round(train_time, 2)
    metrics["infer_time_s"] = round(infer_time, 4)
    return metrics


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
    for model_name in ["LSTM", "GRU", "1D-CNN"]:
        all_results[model_name] = {sc: [] for sc in scenarios}
        logger.info(f"Derin Öğrenme Modeli: {model_name} deneyi başlatılıyor...")
        for seed in exp_cfg.random_seeds:
            np.random.seed(seed)
            for fold_idx, (train_idx, test_idx) in enumerate(
                skab_kfold_splits(X_raw.values, y_raw.values, groups, n_splits=5)
            ):
                logger.info(f"DL Model: {model_name} | Seed: {seed} | Fold: {fold_idx + 1}/5 eğitiliyor...")
                X_tr = X_raw.values[train_idx]
                X_te = X_raw.values[test_idx]
                y_tr = y_raw.values[train_idx]
                y_te = y_raw.values[test_idx]

                # Val için son %20 of train
                val_split = int(len(X_tr) * 0.8)
                X_val = X_tr[val_split:]
                y_val = y_tr[val_split:]
                X_tr2 = X_tr[:val_split]
                y_tr2 = y_tr[:val_split]

                prep = Preprocessor(config.preprocessing)
                X_tr2_p = prep.fit_transform(pd.DataFrame(X_tr2))
                X_val_p = prep.transform(pd.DataFrame(X_val))
                X_te_p = prep.transform(pd.DataFrame(X_te))

                for scenario in ["original", "noise"]:
                    metrics = run_dl_model_skab(
                        model_name,
                        X_tr2_p, y_tr2,
                        X_val_p, y_val,
                        X_te_p, y_te,
                        seed=seed,
                        scenario=scenario,
                        noise_std=exp_cfg.noise_std,
                    )
                    metrics["seed"] = seed
                    metrics["fold"] = fold_idx
                    all_results[model_name][scenario].append(metrics)

                exp_logger.log({
                    "experiment": "SKAB",
                    "model": model_name,
                    "seed": seed,
                    "fold": fold_idx,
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

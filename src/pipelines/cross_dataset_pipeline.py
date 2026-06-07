"""
Cross-Dataset Genellenebilirlik Pipeline'ı.
Modelleri bir veri setinde (PC1 tabanlı) eğitir ve diğerinde test eder.
Sonuçlar 5 random seed ortalaması olarak raporlanır.
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from configs import config
from src.data import SKABLoader, BATADALLoader, Preprocessor
from src.automata import ProbabilisticAutomata
from src.models import ModelFactory, build_sequences
from src.evaluation import compute_metrics, batadal_temporal_split, skab_kfold_splits
from src.utils import get_logger

logger = get_logger("CrossDataset")


def run_cross_dataset_experiment() -> dict:
    exp_cfg = config.experiment
    seeds = exp_cfg.random_seeds
    results = {}

    logger.info("=== ÇAPRAZ VERİ SETİ (CROSS-DATASET) DENEYİ BAŞLIYOR ===")

    # 1. VERİLERİ YÜKLE
    # SKAB
    sk_loader = SKABLoader(config.data)
    sk_df = sk_loader.load()
    sk_X, sk_y = sk_loader.get_features_and_target(sk_df)
    sk_groups = sk_loader.get_groups(sk_df)
    sk_splits = list(skab_kfold_splits(sk_X.values, sk_y.values, sk_groups, n_splits=5))
    sk_train_idx, sk_test_idx = sk_splits[0] # Birinci fold'u kullanalım

    # BATADAL
    bat_loader = BATADALLoader(config.data)
    bat_df = bat_loader.load()
    bat_X, bat_y = bat_loader.get_features_and_target(bat_df)
    (bat_X_tr, bat_y_tr), (bat_X_val, bat_y_val), (bat_X_te, bat_y_te) = batadal_temporal_split(
        bat_X.values, bat_y.values,
        train_ratio=config.data.batadal_train_ratio,
        val_ratio=config.data.batadal_val_ratio
    )

    # 2. PREPROCESS VE PCA YOLUYLA 1-BOYUTLU HALE GETİRME (PC1)
    # SKAB Preprocessing
    sk_prep = Preprocessor(config.preprocessing) # pca_n_components = 1
    sk_X_tr_1d = sk_prep.fit_transform(pd.DataFrame(sk_X.values[sk_train_idx]))
    sk_X_te_1d = sk_prep.transform(pd.DataFrame(sk_X.values[sk_test_idx]))
    sk_y_tr = sk_y.values[sk_train_idx]
    sk_y_te = sk_y.values[sk_test_idx]

    # Val split for SKAB (DL models only)
    sk_val_split = int(len(sk_X_tr_1d) * 0.8)
    sk_X_tr2_1d = sk_X_tr_1d[:sk_val_split]
    sk_y_tr2 = sk_y_tr[:sk_val_split]
    sk_X_val_1d = sk_X_tr_1d[sk_val_split:]
    sk_y_val = sk_y_tr[sk_val_split:]

    # BATADAL Preprocessing
    bat_prep = Preprocessor(config.preprocessing) # pca_n_components = 1
    bat_X_tr_1d = bat_prep.fit_transform(pd.DataFrame(bat_X_tr))
    bat_X_val_1d = bat_prep.transform(pd.DataFrame(bat_X_val))
    bat_X_te_1d = bat_prep.transform(pd.DataFrame(bat_X_te))

    datasets = {
        "SKAB": {
            "train_1d": sk_X_tr_1d, # Automata için
            "train2_1d": sk_X_tr2_1d, # DL için
            "val_1d": sk_X_val_1d,
            "test_1d": sk_X_te_1d,
            "y_train": sk_y_tr,
            "y_train2": sk_y_tr2,
            "y_val": sk_y_val,
            "y_test": sk_y_te,
        },
        "BATADAL": {
            "train_1d": bat_X_tr_1d,
            "train2_1d": bat_X_tr_1d, # DL için val zaten ayrı
            "val_1d": bat_X_val_1d,
            "test_1d": bat_X_te_1d,
            "y_train": bat_y_tr,
            "y_train2": bat_y_tr,
            "y_val": bat_y_val,
            "y_test": bat_y_te,
        }
    }

    # 3. DENEYLERİ KOŞTUR
    models_to_test = ["LSTM", "GRU", "1D-CNN", "Automata"]
    
    for model_name in models_to_test:
        results[model_name] = {}
        for train_ds_name in ["SKAB", "BATADAL"]:
            results[model_name][train_ds_name] = {}
            for test_ds_name in ["SKAB", "BATADAL"]:
                results[model_name][train_ds_name][test_ds_name] = []

    # Her bir seed için çalıştıralım
    for seed in seeds:
        logger.info(f"Seed {seed} çalıştırılıyor...")
        np.random.seed(seed)

        # 3.1 Automata Model Deneyleri
        for train_ds_name in ["SKAB", "BATADAL"]:
            train_data = datasets[train_ds_name]
            # Automata fit
            cfg = config.automata
            automata = ProbabilisticAutomata(cfg)
            automata.fit(train_data["train_1d"].flatten())

            for test_ds_name in ["SKAB", "BATADAL"]:
                test_data = datasets[test_ds_name]
                preds, _ = automata.predict(test_data["test_1d"].flatten())
                
                # Hizalama (offset)
                offset = cfg.window_size - 1 + getattr(cfg, "path_length", 2)
                y_true = test_data["y_test"][offset:]
                min_len = min(len(preds), len(y_true))
                
                metrics = compute_metrics(y_true[:min_len], preds[:min_len])
                results["Automata"][train_ds_name][test_ds_name].append(metrics.get("f1", 0.0))

        # 3.2 Deep Learning Model Deneyleri
        for model_name in ["LSTM", "GRU", "1D-CNN"]:
            for train_ds_name in ["SKAB", "BATADAL"]:
                train_data = datasets[train_ds_name]
                dl_cfg = config.deep_learning
                seq_len = dl_cfg.sequence_length

                # Sekansları oluştur
                try:
                    X_tr_seq, y_tr_seq = build_sequences(train_data["train2_1d"], train_data["y_train2"], seq_len)
                    X_val_seq, y_val_seq = build_sequences(train_data["val_1d"], train_data["y_val"], seq_len)
                except ValueError:
                    logger.warning(f"{model_name} | {train_ds_name} için train sekansı oluşturulamadı.")
                    continue

                # Model oluştur
                model = ModelFactory.create(model_name, dl_cfg)
                input_shape = (X_tr_seq.shape[1], X_tr_seq.shape[2]) # (seq_len, 1)
                model.build(input_shape, seed=seed)

                # Class weights
                neg_count = np.sum(y_tr_seq == 0)
                pos_count = np.sum(y_tr_seq == 1)
                total = len(y_tr_seq)
                class_weight = {
                    0: (total / (2.0 * neg_count)) if neg_count > 0 else 1.0,
                    1: (total / (2.0 * pos_count)) if pos_count > 0 else 1.0
                }

                # Model eğit
                model.fit(X_tr_seq, y_tr_seq, X_val_seq, y_val_seq, class_weight=class_weight)

                # Test et
                for test_ds_name in ["SKAB", "BATADAL"]:
                    test_data = datasets[test_ds_name]
                    try:
                        X_te_seq, y_te_seq = build_sequences(test_data["test_1d"], test_data["y_test"], seq_len)
                        preds = model.predict(X_te_seq)
                        metrics = compute_metrics(y_te_seq, preds)
                        results[model_name][train_ds_name][test_ds_name].append(metrics.get("f1", 0.0))
                    except ValueError:
                        results[model_name][train_ds_name][test_ds_name].append(0.0)

    # 4. SONUÇLARI SAKLA VE TABLOYU OLUŞTUR
    summary_results = {}
    for model_name in models_to_test:
        summary_results[model_name] = {}
        for train_ds_name in ["SKAB", "BATADAL"]:
            summary_results[model_name][train_ds_name] = {}
            for test_ds_name in ["SKAB", "BATADAL"]:
                f1_list = results[model_name][train_ds_name][test_ds_name]
                mean_f1 = np.mean(f1_list) if f1_list else 0.0
                std_f1 = np.std(f1_list) if f1_list else 0.0
                summary_results[model_name][train_ds_name][test_ds_name] = {
                    "mean": float(mean_f1),
                    "std": float(std_f1)
                }

    out_path = os.path.join(config.experiment.results_dir, "cross_dataset_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    logger.info(f"Çapraz veri seti sonuçları kaydedildi: {out_path}")

    # Ekrana yazdır
    print("\n" + "=" * 70)
    print("TABLO 3: CROSS-DATASET PERFORMANS KARŞILAŞTIRMASI (Ortalama F1)")
    print("=" * 70)
    for model_name in models_to_test:
        print(f"\nModel: {model_name}")
        print("-" * 50)
        print(f"{'Train / Test':<18} | {'SKAB (PC1)':<12} | {'BATADAL (PC1)':<12}")
        print("-" * 50)
        for train_ds in ["SKAB", "BATADAL"]:
            res_sk = summary_results[model_name][train_ds]["SKAB"]
            res_bat = summary_results[model_name][train_ds]["BATADAL"]
            print(
                f"Train: {train_ds:<11} | "
                f"{res_sk['mean']:.4f} ± {res_sk['std']:.4f} | "
                f"{res_bat['mean']:.4f} ± {res_bat['std']:.4f}"
            )
    print("=" * 70)

    return summary_results


if __name__ == "__main__":
    run_cross_dataset_experiment()

"""
BATADAL Deney Pipeline'ı.
Zaman sıralı %60/%20/%20 bölme.
5 random seed ile tekrarlanır.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

# --- TENSORFLOW MAC METAL DEADLOCK ÇÖZÜMÜ ---
# TF'nin Mac GPU'suna bağlanıp sistemi kilitlemesini engeller, saf CPU'ya zorlar.
if os.environ.get('FORCE_CPU', 'false').lower() == 'true' or sys.platform == 'darwin':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Configure GPU Memory Growth if GPU is visible
if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
    try:
        import tensorflow as tf
        _gpus = tf.config.list_physical_devices('GPU')
        if _gpus:
            for _gpu in _gpus:
                tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass
# --------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import config
from src.data import BATADALLoader, Preprocessor, add_gaussian_noise
from src.automata import ProbabilisticAutomata
from src.models import ModelFactory, build_sequences
from src.evaluation import compute_metrics, aggregate_seed_results, batadal_temporal_split
from src.explainability import ExplainabilityEngine
from src.utils import get_logger, ExperimentLogger

logger = get_logger("BATADAL_Pipeline")


def run_single_dl_seed_batadal(
    model_name: str,
    seed: int,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    noise_std: float,
) -> dict:
    """Tek bir seed için BATADAL DL modelini eğitip değerlendirir (Multiprocessing uyumlu)."""
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from configs import config
    from src.data import Preprocessor, add_gaussian_noise
    from src.models import ModelFactory, build_sequences
    from src.evaluation import compute_metrics
    import time

    # CPU thread sayısını sınırla ki context switching overhead olmasın
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    seq_len = config.deep_learning.sequence_length

    from copy import deepcopy
    dl_prep_cfg = deepcopy(config.preprocessing)
    dl_prep_cfg.pca_n_components = None  # Disable PCA for DL models to retain full features!
    prep = Preprocessor(dl_prep_cfg)
    X_tr_p = prep.fit_transform(pd.DataFrame(X_train_raw))
    X_val_p = prep.transform(pd.DataFrame(X_val_raw))
    X_te_p = prep.transform(pd.DataFrame(X_test_raw))

    seed_results = {}
    for scenario in ["original", "noise"]:
        if scenario == "noise":
            X_te_in = add_gaussian_noise(X_te_p, std=noise_std, seed=seed)
        else:
            X_te_in = X_te_p

        try:
            X_tr_seq, y_tr_seq = build_sequences(X_tr_p, y_train, seq_len)
            X_val_seq, y_val_seq = build_sequences(X_val_p, y_val, seq_len)
            X_te_seq, y_te_seq = build_sequences(X_te_in, y_test, seq_len)
        except ValueError:
            continue

        model = ModelFactory.create(model_name, config.deep_learning)
        input_shape = (X_tr_seq.shape[1], X_tr_seq.shape[2])
        model.build(input_shape, seed=seed)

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
        metrics["seed"] = seed
        metrics["train_time_s"] = round(train_time, 2)
        metrics["infer_time_s"] = round(infer_time, 4)
        metrics["scenario"] = scenario

        seed_results[scenario] = metrics

    return seed_results


def run_batadal_experiment() -> dict:
    exp_cfg = config.experiment
    exp_logger = ExperimentLogger(exp_cfg.results_dir)

    logger.info("=== BATADAL Deneyi Başlıyor ===")

    loader = BATADALLoader(config.data)
    df = loader.load()
    X_raw, y_raw = loader.get_features_and_target(df)

    logger.info(f"BATADAL yüklendi: {X_raw.shape}, anomali oranı: {y_raw.mean():.3f}")

    (X_train_raw, y_train), (X_val_raw, y_val), (X_test_raw, y_test) = batadal_temporal_split(
        X_raw.values, y_raw.values,
        train_ratio=config.data.batadal_train_ratio,
        val_ratio=config.data.batadal_val_ratio,
    )

    all_results = {}
    scenarios = ["original", "noise", "unseen"]

    # =================================================================
    # DEV ZIRH: TÜM SÜREÇ (AUTOMATA + DL) BU BLOĞUN İÇİNDE ÇALIŞACAK
    # =================================================================
    import sys
    from contextlib import nullcontext
    limit_ctx = threadpool_limits(limits=1, user_api='blas') if sys.platform == 'darwin' else nullcontext()
    backend_ctx = joblib.parallel_backend('sequential') if sys.platform == 'darwin' else nullcontext()
    with backend_ctx, limit_ctx:

        # --- 1. KISIM: AUTOMATA ---
        model_name = "Automata"
        all_results[model_name] = {sc: [] for sc in scenarios}

        for seed in exp_cfg.random_seeds:
            logger.info(f"Automata Deneyi (BATADAL) | Seed: {seed} çalıştırılıyor...")
            np.random.seed(seed)

            prep = Preprocessor(config.preprocessing)
            X_tr_p = prep.fit_transform(pd.DataFrame(X_train_raw))
            X_val_p = prep.transform(pd.DataFrame(X_val_raw))
            X_te_p = prep.transform(pd.DataFrame(X_test_raw))

            train_series = X_tr_p.flatten()

            automata = ProbabilisticAutomata(config.automata)
            automata.fit(train_series)

            engine = ExplainabilityEngine(automata)

            for scenario in scenarios:
                if scenario == "noise":
                    X_in = add_gaussian_noise(X_te_p, std=exp_cfg.noise_std, seed=seed)
                else:
                    X_in = X_te_p

                test_series = X_in.flatten()
                predictions, explanations = automata.predict(test_series)
                cfg = config.automata
                offset = cfg.window_size - 1 + getattr(cfg, "path_length", 2)
                y_true = y_test[offset:]
                y_pred = predictions
                min_len = min(len(y_pred), len(y_true))
                metrics = compute_metrics(y_true[:min_len], y_pred[:min_len])
                metrics["seed"] = seed
                metrics["n_states"] = automata.get_state_count()
                metrics["n_transitions"] = automata.get_transition_density()

                if scenario == "unseen":
                    unseen_count = sum(1 for e in explanations if e["status"] == "unseen")
                    metrics["unseen_rate"] = round(unseen_count / max(len(explanations), 1), 4)
                    metrics["det_rate"] = metrics.get("recall", 0)
                    metrics["map_acc"] = 1 - metrics["unseen_rate"]

                all_results[model_name][scenario].append(metrics)

                exp_logger.log({
                    "experiment": "BATADAL",
                    "model": model_name,
                    "seed": seed,
                    "scenario": scenario,
                    "metrics": metrics,
                })

            if seed == exp_cfg.random_seeds[-1]:
                logger.info("Örnek açıklama çıktısı (ilk 3):")
                for exp_item in explanations[:3]:
                    logger.info(engine.format_decision(exp_item))

        # --- 2. KISIM: DERİN ÖĞRENME MODELLERİ ---
        seq_len = config.deep_learning.sequence_length

        from joblib import Parallel, delayed
        for model_name in ["LSTM", "GRU", "1D-CNN"]:
            all_results[model_name] = {sc: [] for sc in scenarios}
            logger.info(f"Derin Öğrenme Modeli (BATADAL): {model_name} paralel eğitiliyor (5 seeds)...")
            
            results_parallel = Parallel(n_jobs=5)(
                delayed(run_single_dl_seed_batadal)(
                    model_name, seed, X_train_raw, y_train, X_val_raw, y_val, X_test_raw, y_test, exp_cfg.noise_std
                )
                for seed in exp_cfg.random_seeds
            )

            for seed_res in results_parallel:
                if not seed_res:
                    continue
                for scenario in ["original", "noise"]:
                    if scenario in seed_res:
                        metrics = seed_res[scenario]
                        all_results[model_name][scenario].append(metrics)
                        exp_logger.log({
                            "experiment": "BATADAL",
                            "model": model_name,
                            "seed": metrics["seed"],
                            "scenario": scenario,
                            "metrics": metrics,
                        })

    # ZIRH BURADA BİTİYOR, SONUÇLARI YAZDIRIYORUZ
    log_path = exp_logger.save("batadal_results.json")
    logger.info(f"BATADAL sonuçları kaydedildi: {log_path}")

    print("\n" + "=" * 70)
    print("BATADAL SONUÇ ÖZETİ (Ortalama F1 ± Std)")
    print("=" * 70)
    for mdl, scenario_data in all_results.items():
        for scenario, results in scenario_data.items():
            if not results:
                continue
            f1_values = [r.get("f1", 0) for r in results if "f1" in r]
            if f1_values:
                print(
                    f"{mdl:12s} | {scenario:8s} | "
                    f"F1 = {np.mean(f1_values):.4f} ± {np.std(f1_values):.4f}"
                )

    return all_results


if __name__ == "__main__":
    run_batadal_experiment()
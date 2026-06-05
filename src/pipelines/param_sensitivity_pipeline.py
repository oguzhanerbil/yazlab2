"""
Parametre Duyarlılık Analizi Pipeline'ı.
window_size ve alphabet_size değişimlerinin etkisini analiz eder.
"""

import os
import sys
import numpy as np
import pandas as pd
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import config, AutomataConfig
from src.data import SKABLoader, BATADALLoader, Preprocessor
from src.automata import ProbabilisticAutomata
from src.evaluation import compute_metrics, batadal_temporal_split, skab_kfold_splits
from src.utils import get_logger, ExperimentLogger, plot_parameter_sensitivity

logger = get_logger("ParamSensitivity")


def _run_automata_single(
    train_series: np.ndarray,
    test_series: np.ndarray,
    y_test: np.ndarray,
    window_size: int,
    alphabet_size: int,
) -> dict:
    """Verilen parametrelerle tek bir otomata çalıştırır."""
    cfg = deepcopy(config.automata)
    cfg.window_size = window_size
    cfg.alphabet_size = alphabet_size

    automata = ProbabilisticAutomata(cfg)
    automata.fit(train_series)
    predictions, _ = automata.predict(test_series)

    min_len = min(len(predictions), len(y_test))
    metrics = compute_metrics(y_test[:min_len], predictions[:min_len])
    metrics["n_states"] = automata.get_state_count()
    metrics["n_transitions"] = automata.get_transition_density()
    return metrics


def run_parameter_sensitivity(dataset: str = "BATADAL") -> None:
    """
    window_size ve alphabet_size parametrelerini değiştirir,
    F1-score, state sayısı ve geçiş yoğunluğunu raporlar.
    """
    exp_logger = ExperimentLogger(config.experiment.results_dir)
    window_sizes = config.automata.window_sizes
    alphabet_sizes = config.automata.alphabet_sizes

    logger.info(f"=== Parametre Duyarlılık Analizi: {dataset} ===")

    # Veri yükle
    if dataset.upper() == "BATADAL":
        loader = BATADALLoader(config.data)
        df = loader.load()
        X_raw, y_raw = loader.get_features_and_target(df)
        (X_tr, y_tr), _, (X_te, y_te) = batadal_temporal_split(
            X_raw.values, y_raw.values
        )
        prep = Preprocessor(config.preprocessing)
        train_series = prep.fit_transform(pd.DataFrame(X_tr)).flatten()
        test_series = prep.transform(pd.DataFrame(X_te)).flatten()
        y_test = y_te
    else:
        loader = SKABLoader(config.data)
        df = loader.load()
        X_raw, y_raw = loader.get_features_and_target(df)
        groups = loader.get_groups(df)
        # İlk fold'u kullan
        splits = list(skab_kfold_splits(X_raw.values, y_raw.values, groups, n_splits=5))
        train_idx, test_idx = splits[0]
        prep = Preprocessor(config.preprocessing)
        train_series = prep.fit_transform(
            pd.DataFrame(X_raw.values[train_idx])
        ).flatten()
        test_series = prep.transform(
            pd.DataFrame(X_raw.values[test_idx])
        ).flatten()
        y_test = y_raw.values[test_idx]

    # Window size analizi (alphabet_size sabit = 3)
    ws_results = {"F1": [], "States": [], "Transitions": []}
    for ws in window_sizes:
        m = _run_automata_single(train_series, test_series, y_test, ws, 3)
        ws_results["F1"].append(m["f1"])
        ws_results["States"].append(m["n_states"])
        ws_results["Transitions"].append(m["n_transitions"])
        logger.info(f"window={ws}, alpha=3 → F1={m['f1']:.4f}, states={m['n_states']}")
        exp_logger.log({"param": "window_size", "value": ws, "alphabet_size": 3, **m})

    # Alphabet size analizi (window_size sabit = 4)
    as_results = {"F1": [], "States": [], "Transitions": []}
    for as_ in alphabet_sizes:
        m = _run_automata_single(train_series, test_series, y_test, 4, as_)
        as_results["F1"].append(m["f1"])
        as_results["States"].append(m["n_states"])
        as_results["Transitions"].append(m["n_transitions"])
        logger.info(f"window=4, alpha={as_} → F1={m['f1']:.4f}, states={m['n_states']}")
        exp_logger.log({"param": "alphabet_size", "value": as_, "window_size": 4, **m})

    # Grafik
    ws_plot_path = os.path.join(config.experiment.results_dir, f"{dataset}_window_sensitivity.png")
    as_plot_path = os.path.join(config.experiment.results_dir, f"{dataset}_alphabet_sensitivity.png")

    plot_parameter_sensitivity(
        {"F1": ws_results["F1"]}, window_sizes, "Window Size", save_path=ws_plot_path
    )
    plot_parameter_sensitivity(
        {"F1": as_results["F1"]}, alphabet_sizes, "Alphabet Size", save_path=as_plot_path
    )

    exp_logger.save("param_sensitivity.json")

    # Tablo çıktısı
    print("\n=== Window Size Duyarlılığı (Alphabet Size=3) ===")
    print(f"{'WS':>4} {'F1':>8} {'States':>8} {'Trans':>8}")
    for ws, f1, st, tr in zip(window_sizes, ws_results["F1"], ws_results["States"], ws_results["Transitions"]):
        print(f"{ws:>4} {f1:>8.4f} {st:>8} {tr:>8}")

    print("\n=== Alphabet Size Duyarlılığı (Window Size=4) ===")
    print(f"{'AS':>4} {'F1':>8} {'States':>8} {'Trans':>8}")
    for as_, f1, st, tr in zip(alphabet_sizes, as_results["F1"], as_results["States"], as_results["Transitions"]):
        print(f"{as_:>4} {f1:>8.4f} {st:>8} {tr:>8}")


if __name__ == "__main__":
    dataset = sys.argv[1] if len(sys.argv) > 1 else "BATADAL"
    run_parameter_sensitivity(dataset)

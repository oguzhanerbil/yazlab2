"""
Ana Giriş Noktası.
Tüm deneyleri sırasıyla çalıştırır:
  test -> skab -> batadal -> cross -> params -> ablation -> stats -> report

Örnek:
  python main.py --mode all
  python main.py --mode skab
  python main.py --mode report      # mevcut sonuçlardan tablo + grafik üret
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import argparse  # noqa: E402
import traceback  # noqa: E402
import unittest  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from configs import config  # noqa: E402
from src.utils import get_logger  # noqa: E402

logger = get_logger("Main")
MODES = ["all", "test", "skab", "batadal", "cross", "params", "ablation", "stats", "report"]


def run_tests() -> bool:
    suite = unittest.TestLoader().discover("tests", pattern="test_*.py")
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def _step(name, fn):
    logger.info(f"--- {name} başlatılıyor ---")
    try:
        fn()
    except Exception:
        logger.error(f"{name} hatası:\n{traceback.format_exc()}")
        raise


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="YazLab2 – Probabilistic Automata for Time Series Analysis")
    parser.add_argument("--mode", choices=MODES, default="all", help="Çalıştırılacak mod")
    parsed = parser.parse_args(args)
    os.makedirs(config.experiment.results_dir, exist_ok=True)
    mode = parsed.mode

    if mode in ("test", "all"):
        if not run_tests():
            raise SystemExit("Birim testler başarısız.")
        if mode == "test":
            return
    if mode in ("skab", "all"):
        from src.pipelines.skab_pipeline import run_skab_experiment
        _step("SKAB pipeline", run_skab_experiment)
    if mode in ("batadal", "all"):
        from src.pipelines.batadal_pipeline import run_batadal_experiment
        _step("BATADAL pipeline", run_batadal_experiment)
    if mode in ("cross", "all"):
        from src.pipelines.cross_dataset_pipeline import run_cross_dataset_experiment
        _step("Cross-dataset deneyi", run_cross_dataset_experiment)
    if mode in ("params", "all"):
        from src.pipelines.param_sensitivity_pipeline import run_parameter_sensitivity
        _step("Parametre duyarlılık analizi", run_parameter_sensitivity)
    if mode in ("ablation", "all"):
        from src.pipelines.ablation_pipeline import run_automata_ablation
        _step("Otomata ablasyonu", run_automata_ablation)
    if mode in ("stats", "all"):
        from src.evaluation.run_statistical_tests import run_tests as run_stats
        _step("İstatistiksel testler", run_stats)
    if mode in ("stats", "report", "cross", "all"):
        from src.utils.report_builder import build_report
        _step("Rapor ve grafikler", build_report)
    logger.info(f"Tamamlandı. Sonuçlar: {config.experiment.results_dir}/")


if __name__ == "__main__":
    main()

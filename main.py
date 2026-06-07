"""
Ana Giriş Noktası.
Tüm deneyleri sırasıyla çalıştırır.
"""
import os
import sys

# ==============================================================================
# --- APPLE SILICON & TENSORFLOW FINAL BOSS KİLİDİ (EN ÜSTTE OLMALI) ---
# Python hiçbir kütüphaneyi okumadan önce tüm donanım kilitlerini aktif ediyoruz.
import sys
if sys.platform == 'darwin':
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    os.environ['LOKY_MAX_CPU_COUNT'] = '1'
    os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'
    os.environ['TF_METAL_DISABLED'] = '1'

if os.environ.get('FORCE_CPU', 'false').lower() == 'true' or sys.platform == 'darwin':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'  # Windows 24-core CPU için oneDNN hızlandırmasını açıyoruz
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

if sys.platform == 'darwin':
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass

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
# ==============================================================================

import argparse
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs import config
from src.utils import get_logger

logger = get_logger("Main")

def run_tests() -> bool:
    loader = unittest.TestLoader()
    suite = loader.discover("tests", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()

def main(args=None) -> None:
    parser = argparse.ArgumentParser(
        description="YazLab2 – Probabilistic Automata for Time Series Analysis"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "skab", "batadal", "params", "cross", "test"],
        default="all",
        help="Çalıştırılacak mod",
    )
    parser.add_argument(
        "--dataset",
        choices=["SKAB", "BATADAL"],
        default="BATADAL",
        help="Parametre analizi için veri seti",
    )
    parsed = parser.parse_args(args)

    os.makedirs(config.experiment.results_dir, exist_ok=True)

    if parsed.mode in ("test", "all"):
        logger.info("Unit testler çalıştırılıyor...")
        success = run_tests()
        if not success:
            logger.warning("Bazı testler başarısız oldu!")
        if parsed.mode == "test":
            return

    if parsed.mode in ("skab", "all"):
        logger.info("SKAB pipeline başlatılıyor...")
        try:
            from src.pipelines.skab_pipeline import run_skab_experiment
            run_skab_experiment()
        except Exception as e:
            logger.error(f"SKAB pipeline hatası: {e}")

    if parsed.mode in ("batadal", "all"):
        logger.info("BATADAL pipeline başlatılıyor...")
        try:
            from src.pipelines.batadal_pipeline import run_batadal_experiment
            run_batadal_experiment()
        except Exception as e:
            logger.error(f"BATADAL pipeline hatası: {e}")

    if parsed.mode in ("params", "all"):
        logger.info("Parametre duyarlılık analizi başlatılıyor...")
        try:
            from src.pipelines.param_sensitivity_pipeline import run_parameter_sensitivity
            run_parameter_sensitivity(parsed.dataset)
        except Exception as e:
            logger.error(f"Parametre analizi hatası: {e}")

    if parsed.mode in ("cross", "all"):
        logger.info("Çapraz veri seti pipeline'ı başlatılıyor...")
        try:
            from src.pipelines.cross_dataset_pipeline import run_cross_dataset_experiment
            run_cross_dataset_experiment()
        except Exception as e:
            logger.error(f"Çapraz veri seti pipeline hatası: {e}")

    logger.info("Tüm deneyler tamamlandı. Sonuçlar: results/")

if __name__ == "__main__":
    main()
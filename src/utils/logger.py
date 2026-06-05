"""
Merkezi loglama yardımcısı.
Her deney parametreleri ve metrikleri otomatik loglanır.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Standart Python logger döner."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


class ExperimentLogger:
    """Deney parametrelerini ve sonuçlarını JSON olarak kaydeder."""

    def __init__(self, results_dir: str = "results"):
        self._results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self._log: list = []

    def log(self, entry: Dict[str, Any]) -> None:
        entry["timestamp"] = datetime.now().isoformat()
        self._log.append(entry)

    def save(self, filename: str = "experiment_log.json") -> str:
        path = os.path.join(self._results_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._log, f, indent=2, ensure_ascii=False, default=str)
        return path

    def get_all(self) -> list:
        return list(self._log)

"""
SKAB veri seti yükleyici.
valve1 ve valve2 klasörlerindeki CSV dosyaları birleştirilir.
source_group ve source_file sütunları eklenir (model girdisi değil).
"""

import os
import pandas as pd
from pathlib import Path
from typing import Tuple

from configs import DataConfig


class SKABLoader:
    """SKAB veri setini yükler ve birleştirir."""

    def __init__(self, cfg: DataConfig):
        self._cfg = cfg

    def load(self) -> pd.DataFrame:
        """Tüm CSV dosyalarını yükler, birleştirir ve döner."""
        frames = []
        for group_name, folder in [
            ("valve1", self._cfg.skab_valve1_dir),
            ("valve2", self._cfg.skab_valve2_dir),
        ]:
            folder_path = Path(folder)
            if not folder_path.exists():
                raise FileNotFoundError(f"Klasör bulunamadı: {folder_path}")
            csv_files = sorted(folder_path.glob("*.csv"))
            if not csv_files:
                raise ValueError(f"Hiç CSV bulunamadı: {folder_path}")
            for csv_file in csv_files:
                df = pd.read_csv(csv_file, sep=";", parse_dates=["datetime"])
                df["source_group"] = group_name
                df["source_file"] = csv_file.name
                frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        return combined

    def get_features_and_target(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Model girdisi (X) ve hedef (y) sütunlarını ayırır."""
        exclude = set(self._cfg.skab_exclude_cols)
        exclude.add(self._cfg.skab_target_col)
        feature_cols = [c for c in df.columns if c not in exclude]
        X = df[feature_cols].copy()
        y = df[self._cfg.skab_target_col].copy()
        return X, y

    def get_groups(self, df: pd.DataFrame) -> pd.Series:
        """GroupKFold için grup sütunu (source_file) döner."""
        return df["source_file"]

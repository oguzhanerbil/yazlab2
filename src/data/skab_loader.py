"""
SKAB veri seti yükleyici.
valve1 ve valve2 klasörlerindeki tüm CSV dosyaları concat ile birleştirilir.
source_group ve source_file sütunları eklenir (model girdisi DEĞİL; yalnızca
veri takibi, dosya bazlı bölme ve sonuç analizi için).
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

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
            csv_files = sorted(folder_path.glob("*.csv"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
            if not csv_files:
                raise ValueError(f"Hiç CSV bulunamadı: {folder_path}")
            for csv_file in csv_files:
                df = pd.read_csv(csv_file, sep=self._cfg.skab_sep, parse_dates=["datetime"])
                df = df.sort_values("datetime").reset_index(drop=True)
                df["source_group"] = group_name
                # valve1/0.csv ve valve2/0.csv aynı ada sahip: grup anahtarı klasörü de içermeli
                df["source_file"] = f"{group_name}/{csv_file.name}"
                frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        combined[self._cfg.skab_target_col] = combined[self._cfg.skab_target_col].astype(int)
        return combined

    def get_features_and_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Model girdisi (X: yalnızca sensörler) ve hedef (y) sütunlarını ayırır."""
        exclude = set(self._cfg.skab_exclude_cols)
        exclude.add(self._cfg.skab_target_col)
        feature_cols = [c for c in df.columns if c not in exclude]
        X = df[feature_cols].copy()
        y = df[self._cfg.skab_target_col].astype(int).copy()
        return X, y

    def get_groups(self, df: pd.DataFrame) -> pd.Series:
        """GroupKFold için grup sütunu (source_file) döner."""
        return df["source_file"]


def baseline_calibrate(X: pd.DataFrame, groups: np.ndarray, rows: int) -> pd.DataFrame:
    """
    (Ablasyon) Her deney dosyasını kendi ilk `rows` satırının (etiketsiz, normal ısınma
    dönemi) ortalama/std'sine göre z-skorlar. Deneyler arası ortam sıcaklığı gibi
    seviye farklarını giderir. Etiket kullanmaz; ancak test dosyalarının kendi ilk
    satırlarını kullandığı için ana protokolde KAPALIDIR.
    """
    Xc = X.astype(float).copy()
    groups = np.asarray(groups)
    for g in pd.unique(groups):
        idx = np.where(groups == g)[0]
        base = Xc.iloc[idx[:rows]]
        std = base.std().replace(0, 1.0).fillna(1.0)
        Xc.iloc[idx] = (Xc.iloc[idx] - base.mean()) / std
    return Xc


def segment_ids_from_groups(groups: np.ndarray) -> np.ndarray:
    """Ardışık aynı grup değerlerine segment kimliği verir (dosya sınırları)."""
    groups = np.asarray(groups)
    change = np.ones(len(groups), dtype=bool)
    change[1:] = groups[1:] != groups[:-1]
    return np.cumsum(change) - 1

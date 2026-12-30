"""
BATADAL veri seti yükleyici.
Yalnızca Training Dataset 2 kullanılır.
Etiket sütunu: ATT_FLAG (1 = saldırı, -999 = normal / etiketsiz -> 0).
Zaman sütunu (DATETIME) model girdisi değildir; yalnızca sıralama ve bölme için kullanılır.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd

from configs import DataConfig


class BATADALLoader:
    """BATADAL Training Dataset 2 yükleyici ve zaman sıralı bölücü."""

    def __init__(self, cfg: DataConfig):
        self._cfg = cfg

    def load(self) -> pd.DataFrame:
        file_path = Path(self._cfg.batadal_file)
        if not file_path.exists():
            raise FileNotFoundError(f"BATADAL dosyası bulunamadı: {file_path}")

        df = pd.read_csv(file_path, skipinitialspace=True)
        df.columns = df.columns.str.strip()

        time_col = self._cfg.batadal_time_col
        target_col = self._cfg.batadal_target_col
        if time_col not in df.columns:
            raise KeyError(f"Zaman sütunu bulunamadı: {time_col}")
        if target_col not in df.columns:
            raise KeyError(f"Etiket sütunu bulunamadı: {target_col}")

        df[time_col] = pd.to_datetime(df[time_col], format=self._cfg.batadal_date_format)
        df = df.sort_values(time_col).reset_index(drop=True)
        # 1 -> saldırı, diğer her şey (-999) -> normal
        df[target_col] = (pd.to_numeric(df[target_col], errors="coerce") == 1).astype(int)
        return df

    def get_features_and_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Model girdisi ve hedefi ayırır. Zaman sütunu hariç tutulur."""
        exclude = {self._cfg.batadal_target_col, self._cfg.batadal_time_col}
        feature_cols = [c for c in df.columns if c not in exclude]
        return df[feature_cols].copy(), df[self._cfg.batadal_target_col].astype(int).copy()

    def temporal_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Zaman sırasına göre %60 / %20 / %20 bölme."""
        n = len(df)
        train_end = int(n * self._cfg.batadal_train_ratio)
        val_end = train_end + int(n * self._cfg.batadal_val_ratio)
        return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()

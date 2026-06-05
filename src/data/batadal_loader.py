"""
BATADAL veri seti yükleyici.
Yalnızca Training Dataset 2 kullanılır.
Zaman sıralı %60/%20/%20 bölme uygulanır.
"""

import csv
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd

from configs import DataConfig


class BATADALLoader:
    """BATADAL Training Dataset 2 yükleyici ve bölücü."""

    def __init__(self, cfg: DataConfig):
        self._cfg = cfg

    def load(self) -> pd.DataFrame:
        file_path = Path(self._cfg.batadal_file)
        if not file_path.exists():
            raise FileNotFoundError(f"BATADAL dosyası bulunamadı: {file_path}")

        sep = self._detect_sep(file_path)
        # Ham olarak tüm satırları string okuyup daha sonra parse edelim
        df = pd.read_csv(file_path, sep=sep, engine="python", dtype=str)

        # Kolon isimlerini normalize et: boşluk -> _, özel karakterleri temizle, büyük/küçük farkını kaldır
        df.columns = (
            df.columns.str.strip().str.replace(" ", "_").str.replace(r"[^\w_]", "", regex=True)
        )

        # Zaman sütununu bul ve parse et
        time_col = self._find_time_column(df.columns)
        if time_col is None:
            raise KeyError("Tarih sütunu bulunamadı. Beklenen örnekler: DATETIME veya datetime.")
        df[time_col] = self._parse_datetime(
            df[time_col], getattr(self._cfg, "batadal_date_format", None)
        )

        # Sıralama ve index
        df = df.sort_values(time_col).reset_index(drop=True)

        # Hedef (ATT_FLAG) sütununu bul/standartlaştır
        target_col = self._find_target_column(df.columns)
        if target_col is None:
            # yoksa tümüyle 0 yap
            df["ATT_FLAG"] = 0
        else:
            df["ATT_FLAG"] = self._normalize_labels(df[target_col])

        return df

    @staticmethod
    def _detect_sep(file_path: Path) -> str:
        """Dosyadan örnek alıp ayraç (sep) tahmini yapar."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
                sample = fh.read(8192)
                fh.seek(0)
                dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
                return dialect.delimiter
        except Exception:
            # fallback: config'te sep varsa kullan, yoksa virgül
            return getattr(DataConfig, "batadal_sep", ",")

    def _find_time_column(self, cols) -> Optional[str]:
        cfg_time = getattr(self._cfg, "batadal_time_col", None)
        candidates = [cfg_time, "DATETIME", "datetime", "DateTime", "time", "timestamp"]
        candidates = [c for c in candidates if c]
        # normalize candidates same şekilde
        candidates = [c.strip().replace(" ", "_") for c in candidates]
        for c in candidates:
            if c in cols:
                return c
        return None

    @staticmethod
    def _parse_datetime(series: pd.Series, fmt: Optional[str]) -> pd.Series:
        """İlk önce belirtilen formatı dener; başarısız olursa esnek parse."""
        if fmt:
            try:
                return pd.to_datetime(series, format=fmt, dayfirst=True, errors="coerce")
            except Exception:
                pass
        # birçok BATADAL örneği "04/07/16 00" gibi görünüyor -> "%d/%m/%y %H"
        common_formats = ["%d/%m/%y %H", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"]
        for f in common_formats:
            try:
                parsed = pd.to_datetime(series, format=f, dayfirst=True, errors="coerce")
                if parsed.notna().sum() > 0:
                    return parsed
            except Exception:
                continue
        # fallback: pandas'tan esnek parse
        return pd.to_datetime(series, dayfirst=True, errors="coerce")

    def _find_target_column(self, cols) -> Optional[str]:
        cfg_target = getattr(self._cfg, "batadal_target_col", None)
        candidates = [cfg_target, "ATT_FLAG", "att_flag", "anomaly", "changepoint", "attack", "ATT"]
        candidates = [c for c in candidates if c]
        candidates = [c.strip().replace(" ", "_") for c in candidates]
        for c in candidates:
            if c in cols:
                return c
        return None

    @staticmethod
    def _normalize_labels(series: pd.Series) -> pd.Series:
        """Etiketleri 0/1 formatına dönüştürür.
        Numerikse: >0 => 1, aksi halde 0.
        Stringse yaygın 'OK', '-', '0', 'NORMAL' değerleri 0 kabul edilir.
        """
        # Sayısal dönüşüm dene
        num = pd.to_numeric(series, errors="coerce")
        if num.notna().any():
            # negatif/izole sentinel değerler (ör. -999) -> 0, pozitif -> 1
            return (num > 0).astype(int).fillna(0).astype(int)
        # string mantığı
        s = series.astype(str).str.strip().str.upper()
        return (~s.isin(["-", "0", "OK", "NORMAL", "FALSE", "NONE"])).astype(int)

    def get_features_and_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Model girdisi ve hedefi ayırır. Zaman sütunları hariç."""
        time_col = getattr(self._cfg, "batadal_time_col", None)
        target_col = "ATT_FLAG"
        exclude = {target_col}
        if time_col:
            exclude.add(time_col.strip().replace(" ", "_"))
        feature_cols = [c for c in df.columns if c not in exclude]
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        return X, y

    def temporal_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Zaman sırasına göre train/val/test bölümlerine ayırır."""
        n = len(df)
        train_ratio = getattr(self._cfg, "batadal_train_ratio", 0.6)
        val_ratio = getattr(self._cfg, "batadal_val_ratio", 0.2)
        # guard: toplam 1'den küçük/eşit olacak şekilde normalize et
        total = train_ratio + val_ratio
        if total >= 1.0:
            train_ratio = 0.6
            val_ratio = 0.2
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        train = df.iloc[:train_end].copy()
        val = df.iloc[train_end:val_end].copy()
        test = df.iloc[val_end:].copy()
        return train, val, test
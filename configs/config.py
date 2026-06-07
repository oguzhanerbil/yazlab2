"""
Merkezi Konfigürasyon Dosyası
Tüm parametreler burada tanımlanır. Hard-coded değer kullanılmaz.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    # SKAB veri seti
    skab_valve1_dir: str = "data/valve1"
    skab_valve2_dir: str = "data/valve2"
    skab_target_col: str = "anomaly"
    skab_exclude_cols: List[str] = field(
        default_factory=lambda: ["datetime", "changepoint", "source_group", "source_file"]
    )

    # BATADAL veri seti
    batadal_file: str = "data/training_dataset_2_batadal.csv"
    batadal_target_col: str = "ATT_FLAG"          # kontrol et, raporda belirt
    batadal_time_col: str = "DATETIME"
    batadal_train_ratio: float = 0.60
    batadal_val_ratio: float = 0.20
    batadal_test_ratio: float = 0.20              # kalan


@dataclass
class PreprocessingConfig:
    pca_n_components: int = 1                     # tek boyuta indirgeme
    scaler_type: str = "standard"                 # "standard" | "minmax"


@dataclass
class AutomataConfig:
    # Sabit parametreler (karşılaştırma için)
    window_size: int = 4
    alphabet_size: int = 3
    path_length: int = 2

    # Parametre varyasyonu (duyarlılık analizi)
    window_sizes: List[int] = field(default_factory=lambda: [3, 4, 5, 6])
    alphabet_sizes: List[int] = field(default_factory=lambda: [3, 4, 5, 6])

    # Anomali eşiği
    anomaly_threshold: float = 0.1               # path probability < threshold → anomali


@dataclass
class DeepLearningConfig:
    models: List[str] = field(default_factory=lambda: ["LSTM", "GRU", "1D-CNN"])
    epochs: int = 50
    batch_size: int = 32
    patience: int = 5                            # early stopping patience
    learning_rate: float = 1e-3
    sequence_length: int = 32                    # zaman penceresi uzunluğu
    hidden_units: int = 64
    dropout_rate: float = 0.2


@dataclass
class ExperimentConfig:
    random_seeds: List[int] = field(default_factory=lambda: [42, 123, 2026, 7, 999])
    noise_std: float = 0.1                       # Gaussian gürültü std
    results_dir: str = "results"
    log_level: str = "INFO"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    automata: AutomataConfig = field(default_factory=AutomataConfig)
    deep_learning: DeepLearningConfig = field(default_factory=DeepLearningConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)


# Singleton config nesnesi
config = Config()

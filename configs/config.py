"""
Merkezi Konfigürasyon Dosyası
Tüm parametreler burada tanımlanır. Pipeline'lar değerleri yalnızca buradan okur;
bir parametre değiştiğinde tüm sistem (ön işleme, otomata, DL, deneyler, grafikler)
otomatik olarak yeniden üretilir.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    # SKAB veri seti (yalnızca valve1 + valve2)
    skab_valve1_dir: str = "data/valve1"
    skab_valve2_dir: str = "data/valve2"
    skab_sep: str = ";"
    skab_target_col: str = "anomaly"
    skab_exclude_cols: List[str] = field(
        default_factory=lambda: ["datetime", "changepoint", "source_group", "source_file"]
    )
    skab_n_splits: int = 5                        # StratifiedGroupKFold fold sayısı
    skab_inner_val_ratio: float = 0.2             # train dosyalarının doğrulamaya ayrılan oranı
    # Ablasyon: her deneyi kendi normal başlangıç satırlarına göre z-skorlama (ana protokolde kapalı)
    skab_baseline_rows: int = 300

    # BATADAL veri seti (yalnızca Training Dataset 2)
    batadal_file: str = "data/training_dataset_2_batadal.csv"
    batadal_target_col: str = "ATT_FLAG"          # 1 = saldırı, -999 = normal/etiketsiz -> 0
    batadal_time_col: str = "DATETIME"
    batadal_date_format: str = "%d/%m/%y %H"
    batadal_train_ratio: float = 0.60
    batadal_val_ratio: float = 0.20
    batadal_test_ratio: float = 0.20              # kalan


@dataclass
class PreprocessingConfig:
    pca_n_components: int = 1                     # otomata için tek boyut (PC1)
    scaler_type: str = "standard"                 # "standard" | "minmax"
    min_feature_std: float = 1e-8                 # train'de sabit olan sütunlar atılır
    missing_sentinels: List[float] = field(default_factory=lambda: [-999.0, -9999.0])


@dataclass
class AutomataConfig:
    # Sabit parametreler (karşılaştırma için)
    window_size: int = 4                          # sliding window uzunluğu (SAX sembolü)
    alphabet_size: int = 3                        # SAX alfabe büyüklüğü

    # Parametre varyasyonu (duyarlılık analizi)
    window_sizes: List[int] = field(default_factory=lambda: [3, 4, 5, 6])
    alphabet_sizes: List[int] = field(default_factory=lambda: [3, 4, 5, 6])

    # PAA: kaç ham ölçüm tek bir PAA değerine ortalanır
    paa_segment_size: int = 2
    # Path probability: kararda kullanılan ardışık geçiş sayısı (L)
    path_length: int = 2
    # Laplace (add-alpha) smoothing
    smoothing_alpha: float = 1.0
    # Geçişler yalnızca normal (anomaly=0) eğitim parçalarından öğrenilir
    train_on_normal_only: bool = True
    # Unseen pattern eşlemesinde benzerlik ağırlığı: penalty ** edit_distance
    unseen_distance_penalty: float = 0.5
    # True ise P(sequence) = pi(S_ilk) * prod P(S_k|S_k-1) (ortak olasılık). Yönerge formülü
    # yalnızca geçiş çarpımıdır; bu yüzden ana protokolde kapalı, ablasyonda incelenir.
    include_state_prior: bool = False
    # Eşik doğrulama kümesinde F1'i maksimize edecek şekilde seçilir;
    # doğrulamada pozitif yoksa bu değer kullanılır.
    default_threshold: float = 0.01
    # Açıklama raporunda gösterilecek örnek karar sayısı
    n_example_explanations: int = 5


@dataclass
class DeepLearningConfig:
    models: List[str] = field(default_factory=lambda: ["LSTM", "GRU", "1D-CNN"])
    epochs: int = 50
    batch_size: int = 32
    patience: int = 5                             # early stopping patience (val_loss)
    learning_rate: float = 1e-3
    sequence_length: int = 32                     # zaman penceresi uzunluğu
    hidden_units: int = 64
    dense_units: int = 32
    cnn_filters: List[int] = field(default_factory=lambda: [64, 32])
    cnn_kernel_size: int = 3
    dropout_rate: float = 0.2
    use_class_weight: bool = True                 # dengesiz veri için sınıf ağırlığı
    tune_threshold: bool = True                   # eşik doğrulamada F1'e göre seçilir
    default_threshold: float = 0.5


@dataclass
class ExperimentConfig:
    random_seeds: List[int] = field(default_factory=lambda: [42, 123, 2026, 7, 999])
    noise_std: float = 0.1                        # Gaussian gürültü std (standartlaştırılmış uzayda)
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 0.1, 0.25, 0.5, 1.0])
    scenarios: List[str] = field(default_factory=lambda: ["original", "noise", "unseen"])
    significance_level: float = 0.05
    results_dir: str = "results"
    log_level: str = "INFO"
    # Görseller için temsilci koşu (seed, fold)
    plot_seed: int = 42
    plot_fold: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    automata: AutomataConfig = field(default_factory=AutomataConfig)
    deep_learning: DeepLearningConfig = field(default_factory=DeepLearningConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)


# Singleton config nesnesi
config = Config()

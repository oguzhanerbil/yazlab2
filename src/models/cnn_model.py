"""1D-CNN tabanlı anomali sınıflandırıcı (Kiranyaz ve ark., 2021)."""

from configs import DeepLearningConfig
from src.models.keras_base import KerasSequenceModel


class CNNModel(KerasSequenceModel):
    def __init__(self, cfg: DeepLearningConfig):
        super().__init__(cfg, name="1D-CNN")

    def build_network(self, layers, input_shape):
        f1, f2 = self._cfg.cnn_filters[0], self._cfg.cnn_filters[-1]
        k = self._cfg.cnn_kernel_size
        return [
            layers.Conv1D(filters=f1, kernel_size=k, activation="relu", padding="same"),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(filters=f2, kernel_size=k, activation="relu", padding="same"),
            layers.GlobalAveragePooling1D(),
            layers.Dropout(self._cfg.dropout_rate),
            layers.Dense(self._cfg.dense_units, activation="relu"),
        ]

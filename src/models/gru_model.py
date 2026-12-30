"""GRU tabanlı anomali sınıflandırıcı (Cho ve ark., 2014)."""

from configs import DeepLearningConfig
from src.models.keras_base import KerasSequenceModel


class GRUModel(KerasSequenceModel):
    def __init__(self, cfg: DeepLearningConfig):
        super().__init__(cfg, name="GRU")

    def build_network(self, layers, input_shape):
        return [
            layers.GRU(self._cfg.hidden_units, return_sequences=False),
            layers.Dropout(self._cfg.dropout_rate),
            layers.Dense(self._cfg.dense_units, activation="relu"),
        ]

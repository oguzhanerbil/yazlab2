"""
Model fabrikası – model adına göre doğru model sınıfını döner.
"""

from configs import DeepLearningConfig
from src.models.base_model import BaseModel
from src.models.lstm_model import LSTMModel
from src.models.gru_model import GRUModel
from src.models.cnn_model import CNNModel


class ModelFactory:
    """Model adına göre model nesnesi üretir."""

    _registry = {
        "LSTM": LSTMModel,
        "GRU": GRUModel,
        "1D-CNN": CNNModel,
    }

    @classmethod
    def create(cls, model_name: str, cfg: DeepLearningConfig) -> BaseModel:
        key = model_name.upper().replace("1D-CNN", "1D-CNN")
        # normalize
        key = model_name
        if key not in cls._registry:
            raise ValueError(
                f"Bilinmeyen model: '{model_name}'. "
                f"Desteklenen modeller: {list(cls._registry.keys())}"
            )
        return cls._registry[key](cfg)

    @classmethod
    def available_models(cls):
        return list(cls._registry.keys())

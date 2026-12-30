"""
Model fabrikası – model adına göre doğru model sınıfını döner.
- Model registry ve dinamik kayıt
- Model validasyon ve metadata
- Logging ve hata yönetimi
- Singleton pattern ile fabrika yönetimi
"""
import logging
import sys
from typing import Dict, List, Optional, Type, Any
from dataclasses import dataclass
from enum import Enum

from configs import DeepLearningConfig
from src.models.base_model import BaseModel
from src.models.lstm_model import LSTMModel
from src.models.gru_model import GRUModel
from src.models.cnn_model import CNNModel


class ModelType(Enum):
    """Desteklenen model tipleri."""
    LSTM = "LSTM"
    GRU = "GRU"
    CNN_1D = "1D-CNN"
    ATTENTION = "Attention"  # Future
    TRANSFORMER = "Transformer"  # Future


@dataclass
class ModelMetadata:
    """Model metadata ve özellikler."""
    name: str
    model_class: Type[BaseModel]
    description: str
    input_types: List[str]  # ['sequential', 'tabular', 'image']
    output_types: List[str]
    min_samples: int = 100
    recommended_batch_size: int = 32
    supports_pretrained: bool = False
    supports_attention: bool = False
    gpu_optimized: bool = True
    
    def __repr__(self) -> str:
        return (
            f"ModelMetadata(\n"
            f"  name={self.name},\n"
            f"  input_types={self.input_types},\n"
            f"  min_samples={self.min_samples}\n"
            f")"
        )


class ModelFactoryError(Exception):
    """Model fabrikası hatası."""
    pass


class ModelFactory:
    """
    Model fabrikası – Singleton pattern.
    
    Özellikleri:
    - Dinamik model registry
    - Model validasyon
    - Logging ve hata yönetimi
    - Model metadata yönetimi
    """
    
    _instance: Optional['ModelFactory'] = None
    
    def __new__(cls):
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Fabrika başlatma."""
        if self._initialized:
            return
        
        self._registry: Dict[str, ModelMetadata] = {}
        self._logger = self._setup_logger()
        self._initialized = True
        
        # Varsayılan modelleri kaydet
        self._register_default_models()
    
    def _setup_logger(self) -> logging.Logger:
        """Logger yapılandırması."""
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def _register_default_models(self) -> None:
        """Varsayılan modelleri kaydet."""
        try:
            self.register(
                ModelMetadata(
                    name="LSTM",
                    model_class=LSTMModel,
                    description="LSTM tabanlı zaman serisi modeli",
                    input_types=["sequential"],
                    output_types=["binary", "multiclass"],
                    min_samples=50,
                    recommended_batch_size=32,
                    supports_attention=True,
                    gpu_optimized=True
                )
            )
            
            self.register(
                ModelMetadata(
                    name="GRU",
                    model_class=GRUModel,
                    description="GRU tabanlı zaman serisi modeli (LSTM'den daha hızlı)",
                    input_types=["sequential"],
                    output_types=["binary", "multiclass"],
                    min_samples=50,
                    recommended_batch_size=32,
                    supports_attention=True,
                    gpu_optimized=True
                )
            )
            
            self.register(
                ModelMetadata(
                    name="1D-CNN",
                    model_class=CNNModel,
                    description="1D CNN tabanlı zaman serisi modeli (sinyalleri algılamada etkili)",
                    input_types=["sequential"],
                    output_types=["binary", "multiclass"],
                    min_samples=100,
                    recommended_batch_size=64,
                    supports_attention=False,
                    gpu_optimized=True
                )
            )
            
            self._logger.info(
                f"Varsayılan modeller kaydedildi: {self.available_models()}"
            )
        
        except Exception as e:
            self._logger.error(f"Varsayılan model kayıt hatası: {e}", exc_info=True)
            raise ModelFactoryError(f"Varsayılan modeller kaydedilemedi: {e}") from e
    
    def register(self, metadata: ModelMetadata) -> None:
        """
        Yeni model kaydet.
        
        Args:
            metadata: Model metadata
        
        Raises:
            ModelFactoryError: Metadata doğrulaması başarısız
        """
        if not isinstance(metadata, ModelMetadata):
            raise ModelFactoryError("ModelMetadata örneği gerekli")
        
        if not hasattr(metadata.model_class, '__bases__'):
            raise ModelFactoryError(f"{metadata.model_class} geçerli sınıf değil")
        
        if not issubclass(metadata.model_class, BaseModel):
            raise ModelFactoryError(
                f"{metadata.model_class.__name__} BaseModel'den türemeli"
            )
        
        normalized_name = metadata.name.upper().replace(" ", "_").replace("-", "_")
        self._registry[normalized_name] = metadata
        
        self._logger.info(f"Model kaydedildi: {metadata.name}")
    
    def create(
        self, 
        model_name: str, 
        cfg: DeepLearningConfig,
        **kwargs: Any
    ) -> BaseModel:
        """
        Model örneği oluştur.
        
        Args:
            model_name: Model adı (case-insensitive)
            cfg: Deep learning konfigürasyonu
            **kwargs: Model'e geçirilecek ek parametreler
        
        Returns:
            BaseModel örneği
        
        Raises:
            ModelFactoryError: Model bulunamadı veya oluşturma başarısız
        """
        # Adı normalize et
        normalized_name = model_name.upper().replace(" ", "_").replace("-", "_")
        
        self._logger.debug(f"Model oluşturuluyor: {model_name} -> {normalized_name}")
        
        # Registry'de kontrol et
        if normalized_name not in self._registry:
            available = self.available_models()
            raise ModelFactoryError(
                f"Model bulunamadı: '{model_name}'\n"
                f"Desteklenen modeller: {available}"
            )
        
        metadata = self._registry[normalized_name]
        
        # Konfigürasyonu doğrula
        self._validate_config(cfg, metadata)
        
        try:
            # Model örneği oluştur
            model = metadata.model_class(cfg, **kwargs)
            
            self._logger.info(
                f"Model başarıyla oluşturuldu: {metadata.name} "
                f"(parametreler: {model.count_parameters():,})"
            )
            
            return model
        
        except Exception as e:
            self._logger.error(
                f"Model oluşturma hatası ({metadata.name}): {e}",
                exc_info=True
            )
            raise ModelFactoryError(
                f"'{metadata.name}' modeli oluşturulamadı: {e}"
            ) from e
    
    def _validate_config(
        self, 
        cfg: DeepLearningConfig, 
        metadata: ModelMetadata
    ) -> None:
        """Konfigürasyonu model özelliklerine göre doğrula."""
        # Batch size kontrol
        batch_size = getattr(cfg, 'batch_size', 32)
        if batch_size < 1 or batch_size > 1024:
            self._logger.warning(
                f"Batch size uyarısı: {batch_size} (tavsiye: {metadata.recommended_batch_size})"
            )
        
        # Epoch kontrol
        epochs = getattr(cfg, 'epochs', 100)
        if epochs < 1 or epochs > 1000:
            self._logger.warning(f"Epoch sayısı uyarısı: {epochs}")
        
        # Learning rate kontrol
        lr = getattr(cfg, 'learning_rate', 0.001)
        if lr < 1e-6 or lr > 1e-1:
            self._logger.warning(
                f"Learning rate uyarısı: {lr} (tavsiye: 1e-4 ~ 1e-3)"
            )
    
    def get_metadata(self, model_name: str) -> Optional[ModelMetadata]:
        """Model metadata döndür."""
        normalized_name = model_name.upper().replace(" ", "_").replace("-", "_")
        return self._registry.get(normalized_name)
    
    def available_models(self) -> List[str]:
        """Kayıtlı tüm modelleri döndür."""
        return sorted(list(self._registry.keys()))
    
    def get_model_descriptions(self) -> Dict[str, str]:
        """Tüm modellerin açıklamalarını döndür."""
        return {
            name: metadata.description
            for name, metadata in self._registry.items()
        }
    
    def get_models_by_input_type(self, input_type: str) -> List[str]:
        """Belirli giriş tipine uygun modelleri döndür."""
        return [
            name for name, metadata in self._registry.items()
            if input_type in metadata.input_types
        ]
    
    def get_models_by_output_type(self, output_type: str) -> List[str]:
        """Belirli çıkış tipine uygun modelleri döndür."""
        return [
            name for name, metadata in self._registry.items()
            if output_type in metadata.output_types
        ]
    
    def list_all(self) -> str:
        """Tüm modelleri formatlı olarak listele."""
        output = "=== Kayıtlı Modeller ===\n"
        
        for name, metadata in sorted(self._registry.items()):
            output += (
                f"\n{name}\n"
                f"  Açıklama: {metadata.description}\n"
                f"  Giriş tipleri: {', '.join(metadata.input_types)}\n"
                f"  Çıkış tipleri: {', '.join(metadata.output_types)}\n"
                f"  Min örnekler: {metadata.min_samples}\n"
                f"  Tavsiye batch size: {metadata.recommended_batch_size}\n"
                f"  Attention desteği: {'✓' if metadata.supports_attention else '✗'}\n"
                f"  GPU optimized: {'✓' if metadata.gpu_optimized else '✗'}\n"
            )
        
        return output
    
    def __repr__(self) -> str:
        return f"ModelFactory(models={len(self._registry)})"


# --- Uyumluluk fonksiyonları (eski API) ---

def create_model(model_name: str, cfg: DeepLearningConfig) -> BaseModel:
    """(Uyumluluk) Model oluştur."""
    factory = ModelFactory()
    return factory.create(model_name, cfg)


def available_models() -> List[str]:
    """(Uyumluluk) Desteklenen modelleri döndür."""
    factory = ModelFactory()
    return factory.available_models()


def get_model_description(model_name: str) -> Optional[str]:
    """(Uyumluluk) Model açıklamasını döndür."""
    factory = ModelFactory()
    metadata = factory.get_metadata(model_name)
    return metadata.description if metadata else None
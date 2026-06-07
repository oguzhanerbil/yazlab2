"""
Model arayüzü (abstract base class).
Tüm derin öğrenme modelleri bu arayüzü uygular.

Özellikler:
- Abstract interface tanımı
- Model metadata ve bilgileri
- Persistence (kaydetme/yükleme)
- Model özeti ve parametre sayısı
- Validasyon ve hata yönetimi
- Logging ve raporlama
"""

import logging
import sys
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import json


class ModelPhase(Enum):
    """Model aşamaları."""
    UNBUILT = "unbuilt"
    BUILT = "built"
    TRAINING = "training"
    TRAINED = "trained"
    EVALUATING = "evaluating"


@dataclass
class ModelInfo:
    """Model bilgileri."""
    name: str
    version: str
    framework: str  # 'tensorflow', 'pytorch', 'sklearn'
    task_type: str  # 'binary_classification', 'multiclass', 'regression'
    input_shape: Optional[Tuple[int, ...]] = None
    output_shape: Optional[Tuple[int, ...]] = None
    parameters: int = 0
    trainable_parameters: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Dict'e dönüştür."""
        return {
            "name": self.name,
            "version": self.version,
            "framework": self.framework,
            "task_type": self.task_type,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "parameters": self.parameters,
            "trainable_parameters": self.trainable_parameters
        }


@dataclass
class TrainingMetrics:
    """Eğitim metrikleri."""
    epoch: int
    train_loss: float
    train_accuracy: Optional[float] = None
    val_loss: Optional[float] = None
    val_accuracy: Optional[float] = None
    learning_rate: Optional[float] = None
    batch_size: int = 32
    
    def to_dict(self) -> Dict[str, Any]:
        """Dict'e dönüştür."""
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size
        }


class BaseModelError(Exception):
    """Model hatası."""
    pass


class BaseModel(ABC):
    """
    Tüm modellerin uyması gereken arayüz.
    
    Özellikleri:
    - Model inşası ve eğitimi
    - Tahmin üretimi
    - Persistence (kaydet/yükle)
    - Metadata yönetimi
    - Logging ve raporlama
    """

    def __init__(self, name: str, framework: str = "tensorflow", **kwargs):
        """
        Model başlatma.
        
        Args:
            name: Model adı
            framework: Framework tipi ('tensorflow', 'pytorch', 'sklearn')
            **kwargs: Framework spesifik parametreler
        """
        self._name = name
        self._framework = framework
        self._logger = self._setup_logger()
        
        self._phase = ModelPhase.UNBUILT
        self._info: Optional[ModelInfo] = None
        self._training_history: List[TrainingMetrics] = []
        self._best_epoch = 0
        self._best_val_loss = float('inf')
        
        self._logger.info(f"Model başlatıldı: {name}")
    
    def _setup_logger(self) -> logging.Logger:
        """Logger yapılandırması."""
        logger = logging.getLogger(f"{__name__}.{self._name}")
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    @abstractmethod
    def build(self, input_shape: Tuple[int, ...], **kwargs) -> None:
        """
        Modeli inşa eder.
        
        Args:
            input_shape: Giriş şekli (örn: (None, 100, 50))
            **kwargs: Framework spesifik parametreler
        
        Raises:
            BaseModelError: İnşa başarısız
        """
        pass

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        validation_split: float = 0.2,
        early_stopping: bool = True,
        patience: int = 10,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Modeli eğitir.
        
        Args:
            X_train: Eğitim verisi
            y_train: Eğitim etiketleri
            X_val: Validasyon verisi (opsiyonel)
            y_val: Validasyon etiketleri (opsiyonel)
            epochs: Epoch sayısı
            batch_size: Batch boyutu
            validation_split: Validasyon split oranı (X_val None ise)
            early_stopping: Erken durdurma
            patience: Early stopping patience
            **kwargs: Framework spesifik parametreler
        
        Returns:
            Eğitim history dictionary'si
        
        Raises:
            BaseModelError: Eğitim başarısız
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Tahmin üretir (sınıf etiketi: 0/1).
        
        Args:
            X: Giriş verisi
        
        Returns:
            Tahmin edilen etiketler (int array)
        
        Raises:
            BaseModelError: Model eğitilmemiş veya tahmin başarısız
        """
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Olasılık tahminleri üretir.
        
        Args:
            X: Giriş verisi
        
        Returns:
            Sınıf olasılıkları (float array, 0-1 arası)
        
        Raises:
            BaseModelError: Model eğitilmemiş veya tahmin başarısız
        """
        pass

    def _validate_inputs(
        self,
        X: np.ndarray,
        y: np.ndarray,
        stage: str = "train"
    ) -> None:
        """Giriş verilerini doğrula."""
        if not isinstance(X, np.ndarray):
            raise BaseModelError(f"X numpy array olmalı, {type(X)} verildi")
        
        if not isinstance(y, np.ndarray):
            raise BaseModelError(f"y numpy array olmalı, {type(y)} verildi")
        
        if len(X) != len(y):
            raise BaseModelError(
                f"X ve y boyutları uyuşmuyor: {len(X)} vs {len(y)}"
            )
        
        if len(X) == 0:
            raise BaseModelError(f"Boş veri seti ({stage})")
        
        if np.isnan(X).any() or np.isnan(y).any():
            raise BaseModelError(f"NaN değerler var ({stage})")
        
        if np.isinf(X).any():
            raise BaseModelError(f"Sonsuz değerler var ({stage})")
        
        self._logger.debug(f"Giriş doğrulaması başarılı ({stage}): X={X.shape}, y={y.shape}")

    def count_parameters(self) -> int:
        """
        Model parametre sayısını döndür.
        Framework uyumlu olarak override edilmeli.
        """
        if self._info:
            return self._info.parameters
        return 0

    def count_trainable_parameters(self) -> int:
        """
        Eğitilebilir parametre sayısını döndür.
        Framework uyumlu olarak override edilmeli.
        """
        if self._info:
            return self._info.trainable_parameters
        return 0

    def get_model_info(self) -> ModelInfo:
        """Model bilgilerini döndür."""
        if self._info is None:
            raise BaseModelError("Model inşa edilmemiş")
        return self._info

    def get_training_history(self) -> List[TrainingMetrics]:
        """Eğitim history döndür."""
        return self._training_history

    def get_best_epoch(self) -> Tuple[int, float]:
        """En iyi epoch ve loss'u döndür."""
        return self._best_epoch, self._best_val_loss

    def is_built(self) -> bool:
        """Model inşa edılmiş mi?"""
        return self._phase != ModelPhase.UNBUILT

    def is_trained(self) -> bool:
        """Model eğitilmiş mi?"""
        return self._phase in (ModelPhase.TRAINED, ModelPhase.EVALUATING)

    def get_phase(self) -> ModelPhase:
        """Modelin mevcut aşamasını döndür."""
        return self._phase

    def save(self, filepath: str, save_weights_only: bool = False) -> None:
        """
        Modeli kaydet.
        
        Args:
            filepath: Kayıt yolu
            save_weights_only: Sadece ağırlıkları kaydet
        
        Raises:
            BaseModelError: Kayıt başarısız
        """
        if not self.is_built():
            raise BaseModelError("Built olmayan model kaydedilemez")
        
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            self._logger.info(f"Model kaydediliyor: {filepath}")
            self._save_impl(str(path), save_weights_only)
            
            # Metadata kaydet
            metadata_path = path.with_suffix('.json')
            metadata = {
                "model_info": self._info.to_dict() if self._info else {},
                "training_history": [m.to_dict() for m in self._training_history],
                "best_epoch": self._best_epoch,
                "best_val_loss": self._best_val_loss
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self._logger.info(f"Model başarıyla kaydedildi: {filepath}")
        
        except Exception as e:
            self._logger.error(f"Model kayıt hatası: {e}", exc_info=True)
            raise BaseModelError(f"Model kaydedilemedi: {e}") from e

    def load(self, filepath: str) -> None:
        """
        Modeli yükle.
        
        Args:
            filepath: Yükleme yolu
        
        Raises:
            BaseModelError: Yükleme başarısız
        """
        try:
            path = Path(filepath)
            
            if not path.exists():
                raise BaseModelError(f"Model dosyası bulunamadı: {filepath}")
            
            self._logger.info(f"Model yükleniyor: {filepath}")
            self._load_impl(str(path))
            
            # Metadata yükle
            metadata_path = path.with_suffix('.json')
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                self._best_epoch = metadata.get('best_epoch', 0)
                self._best_val_loss = metadata.get('best_val_loss', float('inf'))
            
            self._phase = ModelPhase.TRAINED
            self._logger.info(f"Model başarıyla yüklendi: {filepath}")
        
        except Exception as e:
            self._logger.error(f"Model yükleme hatası: {e}", exc_info=True)
            raise BaseModelError(f"Model yüklenemedi: {e}") from e

    @abstractmethod
    def _save_impl(self, filepath: str, save_weights_only: bool) -> None:
        """Framework spesifik kayıt implementasyonu."""
        pass

    @abstractmethod
    def _load_impl(self, filepath: str) -> None:
        """Framework spesifik yükleme implementasyonu."""
        pass

    def summary(self) -> str:
        """Model özeti."""
        if not self.is_built():
            return "Model inşa edilmemiş"
        
        output = (
            f"\n{'='*60}\n"
            f"Model: {self._name}\n"
            f"Framework: {self._framework}\n"
            f"Aşama: {self._phase.value}\n"
            f"{'='*60}\n"
        )
        
        if self._info:
            info = self._info
            output += (
                f"Giriş şekli: {info.input_shape}\n"
                f"Çıkış şekli: {info.output_shape}\n"
                f"Toplam parametreler: {info.parameters:,}\n"
                f"Eğitilebilir parametreler: {info.trainable_parameters:,}\n"
                f"{'='*60}\n"
            )
        
        if self._training_history:
            output += (
                f"Eğitim geçmişi: {len(self._training_history)} epoch\n"
                f"En iyi epoch: {self._best_epoch} (val_loss={self._best_val_loss:.4f})\n"
                f"{'='*60}\n"
            )
        
        return output

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self._name}, "
            f"phase={self._phase.value}, "
            f"params={self.count_parameters():,}"
            f")"
        )
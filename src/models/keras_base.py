"""
Keras tabanlı dizi sınıflandırıcıların ortak temeli.
LSTM / GRU / 1D-CNN yalnızca ağ gövdesini (build_network) tanımlar; eğitim,
early stopping, sınıf ağırlığı, eşik seçimi ve kaydetme burada ortaktır.
"""

from abc import abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np

from configs import DeepLearningConfig
from src.models.base_model import BaseModel, BaseModelError, ModelInfo, ModelPhase


class KerasSequenceModel(BaseModel):
    """(batch, seq_len, n_features) -> P(anomaly) üreten ikili sınıflandırıcı."""

    def __init__(self, cfg: DeepLearningConfig, name: str):
        super().__init__(name=name, framework="tensorflow")
        self._cfg = cfg
        self._model = None
        self.threshold: float = float(cfg.default_threshold)

    @abstractmethod
    def build_network(self, layers, input_shape: Tuple[int, ...]):
        """Keras katman listesi döner (Input hariç, çıkış sigmoid hariç)."""

    def build(self, input_shape: Tuple[int, ...], **kwargs) -> None:
        import tensorflow as tf
        from tensorflow.keras import layers, models, optimizers

        seed = int(kwargs.get("seed", 42))
        tf.keras.utils.set_random_seed(seed)      # python + numpy + tensorflow
        body = self.build_network(layers, input_shape)
        model = models.Sequential(
            [layers.Input(shape=input_shape), *body, layers.Dense(1, activation="sigmoid")],
            name=f"{self._name.replace('-', '')}_Anomaly_Detector",
        )
        model.compile(
            optimizer=optimizers.Adam(self._cfg.learning_rate),
            loss="binary_crossentropy",
        )
        self._model = model
        n_params = int(model.count_params())
        self._info = ModelInfo(
            name=self._name, version="1.0", framework="tensorflow",
            task_type="binary_classification", input_shape=tuple(input_shape),
            output_shape=(1,), parameters=n_params, trainable_parameters=n_params,
        )
        self._phase = ModelPhase.BUILT

    def fit(self, X_train, y_train, X_val=None, y_val=None, **kwargs) -> Dict[str, Any]:
        from tensorflow.keras.callbacks import EarlyStopping

        if self._model is None:
            raise BaseModelError("Önce build() çağırın.")
        y_train = np.asarray(y_train, dtype=np.float32)
        class_weight = None
        if self._cfg.use_class_weight:
            n, n_pos = len(y_train), float(y_train.sum())
            if 0 < n_pos < n:
                class_weight = {0: n / (2.0 * (n - n_pos)), 1: n / (2.0 * n_pos)}

        callbacks, validation_data = [], None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            validation_data = (X_val, np.asarray(y_val, dtype=np.float32))
            callbacks.append(EarlyStopping(monitor="val_loss", patience=self._cfg.patience,
                                           restore_best_weights=True))
        self._phase = ModelPhase.TRAINING
        history = self._model.fit(
            X_train, y_train,
            epochs=self._cfg.epochs,
            batch_size=self._cfg.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            class_weight=class_weight,
            shuffle=True,
            verbose=0,
        )
        self._phase = ModelPhase.TRAINED
        h = history.history
        self.epochs_trained = len(h.get("loss", []))
        if "val_loss" in h:
            self._best_epoch = int(np.argmin(h["val_loss"])) + 1
            self._best_val_loss = float(np.min(h["val_loss"]))
        return h

    def calibrate_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Doğrulamada F1'i en büyükleyen olasılık eşiği (test verisine dokunmaz)."""
        from sklearn.metrics import precision_recall_curve

        y_val = np.asarray(y_val, dtype=int)
        if not self._cfg.tune_threshold or y_val.min() == y_val.max():
            self.threshold = float(self._cfg.default_threshold)
            return self.threshold
        proba = self.predict_proba(X_val)
        prec, rec, thr = precision_recall_curve(y_val, proba)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        self.threshold = float(thr[int(np.nanargmax(f1))])
        return self.threshold

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise BaseModelError("Model inşa edilmedi.")
        return self._model.predict(X, batch_size=1024, verbose=0).flatten()

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        thr = self.threshold if threshold is None else threshold
        return (self.predict_proba(X) >= thr).astype(int)

    def _save_impl(self, filepath: str, save_weights_only: bool) -> None:
        if save_weights_only:
            self._model.save_weights(filepath)
        else:
            self._model.save(filepath)

    def _load_impl(self, filepath: str) -> None:
        import tensorflow as tf
        self._model = tf.keras.models.load_model(filepath)

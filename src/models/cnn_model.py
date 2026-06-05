"""
1D-CNN tabanlı anomali dedektörü.
"""

import numpy as np
from typing import Optional, Tuple

from configs import DeepLearningConfig
from src.models.base_model import BaseModel


class CNNModel(BaseModel):
    """1D-CNN tabanlı zaman serisi sınıflandırıcı."""

    def __init__(self, cfg: DeepLearningConfig):
        self._cfg = cfg
        self._model = None

    def build(self, input_shape: Tuple[int, ...], **kwargs) -> None:
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, models, optimizers

            tf.random.set_seed(kwargs.get("seed", 42))

            model = models.Sequential(
                [
                    layers.Input(shape=input_shape),
                    layers.Conv1D(
                        filters=64, kernel_size=3, activation="relu", padding="same"
                    ),
                    layers.MaxPooling1D(pool_size=2),
                    layers.Conv1D(
                        filters=32, kernel_size=3, activation="relu", padding="same"
                    ),
                    layers.GlobalAveragePooling1D(),
                    layers.Dropout(self._cfg.dropout_rate),
                    layers.Dense(32, activation="relu"),
                    layers.Dense(1, activation="sigmoid"),
                ],
                name="CNN1D_Anomaly_Detector",
            )
            model.compile(
                optimizer=optimizers.Adam(self._cfg.learning_rate),
                loss="binary_crossentropy",
                metrics=["accuracy"],
            )
            self._model = model
        except ImportError:
            raise ImportError("TensorFlow yüklü değil.")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> dict:
        from tensorflow.keras.callbacks import EarlyStopping

        callbacks = []
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
            callbacks.append(
                EarlyStopping(
                    monitor="val_loss",
                    patience=self._cfg.patience,
                    restore_best_weights=True,
                )
            )

        history = self._model.fit(
            X_train,
            y_train,
            epochs=self._cfg.epochs,
            batch_size=self._cfg.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=0,
        )
        return history.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X, verbose=0).flatten()

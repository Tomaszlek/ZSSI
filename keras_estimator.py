"""TensorFlow Sequential classifier compatible with scikit-learn pipelines."""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted, validate_data


class KerasSequentialEstimator(ClassifierMixin, BaseEstimator):
    """Encode labels per fit and build a fresh multiclass network in each fold."""

    def __init__(self, neurons=32, learning_rate=0.001, epochs=20,
                 batch_size=64, class_weight="balanced", random_state=42,
                 max_dense_mb=512, verbose=0):
        self.neurons = neurons
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.random_state = random_state
        self.max_dense_mb = max_dense_mb
        self.verbose = verbose

    def _dense(self, X):
        required_mb = X.shape[0] * X.shape[1] * 4 / 1024**2
        if required_mb > self.max_dense_mb:
            raise MemoryError(
                f"Dense float32 input needs {required_mb:.1f} MiB, "
                f"limit is {self.max_dense_mb} MiB. Reduce the sample size."
            )
        if sparse.issparse(X):
            return X.astype(np.float32).toarray()
        return np.asarray(X, dtype=np.float32)

    def fit(self, X, y):
        # Lazy import keeps cloning and preprocessing usable without TensorFlow.
        import tensorflow as tf

        X, y = validate_data(self, X, y, accept_sparse="csr", dtype=np.float32)
        X = self._dense(X)
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("At least two classes are required for training.")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)
        self.model_ = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(X.shape[1],)),
            tf.keras.layers.Dense(self.neurons, activation="relu"),
            tf.keras.layers.Dense(len(self.classes_), activation="softmax"),
        ])
        self.model_.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        weights = None
        if self.class_weight is not None:
            weights = compute_sample_weight(self.class_weight, y).astype(np.float32)
        history = self.model_.fit(
            X, encoded_y.astype(np.int32), sample_weight=weights,
            epochs=self.epochs, batch_size=self.batch_size, verbose=self.verbose,
        )
        self.history_ = history.history
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        X = validate_data(self, X, reset=False, accept_sparse="csr", dtype=np.float32)
        # Densify prediction batches rather than the complete test matrix.
        predictions = []
        for start in range(0, X.shape[0], self.batch_size):
            batch = self._dense(X[start:start + self.batch_size])
            predictions.append(np.asarray(self.model_(batch, training=False)))
        return np.concatenate(predictions, axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

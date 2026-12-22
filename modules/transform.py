"""TensorFlow Transform preprocessing module for Credit Risk Prediction."""

from typing import Any, Dict

import tensorflow as tf
import tensorflow_transform as tft

from modules.constants import (
    CATEGORICAL_FEATURES,
    LABEL_KEY,
    LOG_NUMERICAL_FEATURES,
    NUMERICAL_FEATURES,
    OOV_SIZE,
    transformed_name,
)


def _to_dense_1d(tensor: Any, default_value: Any) -> tf.Tensor:
    """Convert a SparseTensor or 2D dense Tensor into a flat 1D dense Tensor."""
    if isinstance(tensor, tf.sparse.SparseTensor):
        tensor = tf.sparse.to_dense(
            tf.SparseTensor(
                tensor.indices,
                tensor.values,
                [tensor.dense_shape[0], 1],
            ),
            default_value,
        )
    return tf.reshape(tensor, [-1])


def _one_hot_encode(index_tensor: tf.Tensor, depth: int) -> tf.Tensor:
    """Encode integer vocabulary indices into a 2D one-hot float matrix."""
    encoded = tf.one_hot(index_tensor, depth=depth)
    return tf.reshape(encoded, [-1, depth])


def preprocessing_fn(inputs: Dict[str, Any]) -> Dict[str, tf.Tensor]:
    """TFX Transform callback that preprocesses raw credit risk features.

    Applies vocabulary indexing + one-hot encoding for categorical features,
    log1p + z-score normalization for skewed monetary features, and z-score
    normalization for continuous numerical features.

    Args:
        inputs: Mapping from raw feature names to input Tensors.

    Returns:
        Mapping from transformed feature names to preprocessed Tensors.
    """
    outputs: Dict[str, tf.Tensor] = {}

    for key, dim in CATEGORICAL_FEATURES.items():
        vocab_idx = tft.compute_and_apply_vocabulary(
            _to_dense_1d(inputs[key], ""),
            top_k=dim,
            num_oov_buckets=OOV_SIZE,
        )
        outputs[transformed_name(key)] = _one_hot_encode(
            vocab_idx, depth=dim + OOV_SIZE
        )

    for key in LOG_NUMERICAL_FEATURES:
        raw_float = tf.cast(_to_dense_1d(inputs[key], 0.0), tf.float32)
        non_negative = tf.maximum(raw_float, 0.0)
        scaled = tft.scale_to_z_score(tf.math.log1p(non_negative))
        outputs[transformed_name(key)] = tf.reshape(scaled, [-1, 1])

    for key in NUMERICAL_FEATURES:
        raw_float = tf.cast(_to_dense_1d(inputs[key], 0.0), tf.float32)
        scaled = tft.scale_to_z_score(raw_float)
        outputs[transformed_name(key)] = tf.reshape(scaled, [-1, 1])

    outputs[transformed_name(LABEL_KEY)] = tf.cast(
        _to_dense_1d(inputs[LABEL_KEY], 0), tf.int64
    )

    return outputs

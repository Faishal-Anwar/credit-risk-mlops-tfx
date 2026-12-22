"""Shared data input and Wide & Deep model builders for Tuner and Trainer."""

from dataclasses import dataclass
from typing import List, Optional

import tensorflow as tf
import tensorflow_transform as tft

from modules.constants import (
    CATEGORICAL_FEATURES,
    DEFAULT_BATCH_SIZE,
    LABEL_KEY,
    LOG_NUMERICAL_FEATURES,
    NUMERICAL_FEATURES,
    OOV_SIZE,
    transformed_name,
)


@dataclass
class ModelHyperparams:
    """Hyperparameters defining the Wide & Deep Tabular Neural Network."""

    num_layers: int = 3
    dense_units: int = 128
    dropout_rate: float = 0.2
    learning_rate: float = 1e-3


def gzip_reader_fn(filenames: List[str]) -> tf.data.TFRecordDataset:
    """Read GZIP-compressed TFRecord files."""
    return tf.data.TFRecordDataset(filenames, compression_type="GZIP")


def input_fn(
    file_pattern: List[str],
    tf_transform_output: tft.TFTransformOutput,
    num_epochs: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tf.data.Dataset:
    """Build a batched tf.data.Dataset from transformed TFRecord examples.

    Args:
        file_pattern: File path patterns pointing to transformed TFRecords.
        tf_transform_output: TensorFlow Transform output wrapper.
        num_epochs: Number of epochs to repeat, or None for infinite repeat.
        batch_size: Batch size for training or evaluation.

    Returns:
        Batched ``tf.data.Dataset`` yielding ``(features, label)`` pairs.
    """
    feature_spec = tf_transform_output.transformed_feature_spec().copy()
    return tf.data.experimental.make_batched_features_dataset(
        file_pattern=file_pattern,
        batch_size=batch_size,
        features=feature_spec,
        reader=gzip_reader_fn,
        num_epochs=num_epochs,
        label_key=transformed_name(LABEL_KEY),
    )


def create_input_layers() -> List[tf.keras.Input]:
    """Create Keras Input layers matching all transformed credit features."""
    inputs: List[tf.keras.Input] = []
    for key, dim in CATEGORICAL_FEATURES.items():
        inputs.append(
            tf.keras.Input(shape=(dim + OOV_SIZE,), name=transformed_name(key))
        )
    for key in LOG_NUMERICAL_FEATURES + NUMERICAL_FEATURES:
        inputs.append(tf.keras.Input(shape=(1,), name=transformed_name(key)))
    return inputs


def build_wide_and_deep_model(
    hyperparams: ModelHyperparams,
    include_pr_metrics: bool = False,
) -> tf.keras.Model:
    """Build and compile the Wide & Deep Tabular Neural Network.

    Combines a direct linear (wide) skip connection from all transformed
    features with a deep MLP branch (Dense -> BatchNorm -> Dropout) for
    tabular credit default risk estimation.

    Args:
        hyperparams: Network depth, width, dropout, and learning rate.
        include_pr_metrics: Whether to also compile Precision and Recall.

    Returns:
        Compiled Keras binary classification model.
    """
    input_layers = create_input_layers()
    concat_features = tf.keras.layers.concatenate(input_layers, name="concat")

    deep = concat_features
    for idx in range(hyperparams.num_layers):
        units = (
            max(32, hyperparams.dense_units // (2**idx))
            if idx > 0
            else hyperparams.dense_units
        )
        deep = tf.keras.layers.Dense(
            units, activation="relu", name=f"deep_dense_{idx}"
        )(deep)
        deep = tf.keras.layers.BatchNormalization(name=f"deep_bn_{idx}")(deep)
        deep = tf.keras.layers.Dropout(
            hyperparams.dropout_rate, name=f"deep_dropout_{idx}"
        )(deep)

    wide_and_deep = tf.keras.layers.concatenate(
        [concat_features, deep], name="wide_deep_fusion"
    )
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", name="loan_status_prob"
    )(wide_and_deep)

    metrics = [
        tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
        tf.keras.metrics.AUC(name="auc"),
    ]
    if include_pr_metrics:
        metrics.extend(
            [
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
            ]
        )

    model = tf.keras.Model(inputs=input_layers, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=hyperparams.learning_rate
        ),
        loss="binary_crossentropy",
        metrics=metrics,
    )
    return model

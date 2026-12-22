"""TFX Trainer module for Credit Risk Prediction."""

import os
from typing import Any, Dict, List

import tensorflow as tf
import tensorflow_transform as tft
from tfx.components.trainer.fn_args_utils import FnArgs

from modules.constants import LABEL_KEY
from modules.model_utils import (
    ModelHyperparams,
    build_wide_and_deep_model,
    input_fn,
)

NUM_EPOCHS = 25


def _get_serve_tf_examples_fn(
    model: tf.keras.Model,
    tf_transform_output: tft.TFTransformOutput,
) -> Any:
    """Return a serving function parsing serialized raw tf.train.Example protos."""
    model.tft_layer = tf_transform_output.transform_features_layer()

    @tf.function
    def serve_tf_examples_fn(serialized_tf_examples: tf.Tensor) -> tf.Tensor:
        """Transform raw serialized examples and return default risk scores."""
        feature_spec = tf_transform_output.raw_feature_spec()
        feature_spec.pop(LABEL_KEY)
        parsed_features = tf.io.parse_example(
            serialized_tf_examples, feature_spec
        )
        transformed_features = model.tft_layer(parsed_features)
        return model(transformed_features)

    return serve_tf_examples_fn


def _extract_hyperparams(raw_hp: Dict[str, Any]) -> ModelHyperparams:
    """Convert raw KerasTuner dictionary values into a ModelHyperparams object."""
    return ModelHyperparams(
        num_layers=int(raw_hp.get("num_layers", 3)),
        dense_units=int(raw_hp.get("dense_units", 128)),
        dropout_rate=float(raw_hp.get("dropout_rate", 0.2)),
        learning_rate=float(raw_hp.get("learning_rate", 1e-3)),
    )


def _build_callbacks(serving_model_dir: str) -> List[tf.keras.callbacks.Callback]:
    """Configure TensorBoard, EarlyStopping, and ReduceLROnPlateau callbacks."""
    log_dir = os.path.join(os.path.dirname(serving_model_dir), "logs")
    return [
        tf.keras.callbacks.TensorBoard(log_dir=log_dir, update_freq="epoch"),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]


def run_fn(fn_args: FnArgs) -> None:
    """TFX Trainer entry point: trains and exports the SavedModel with TFT graph.

    Args:
        fn_args: TFX FnArgs containing input files, hyperparameters, and output dir.
    """
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_output)

    train_dataset = input_fn(
        fn_args.train_files, tf_transform_output, num_epochs=None
    )
    eval_dataset = input_fn(
        fn_args.eval_files, tf_transform_output, num_epochs=None
    )

    raw_hp: Dict[str, Any] = {}
    if fn_args.hyperparameters:
        raw_hp = fn_args.hyperparameters.get("values", {})

    model = build_wide_and_deep_model(
        _extract_hyperparams(raw_hp), include_pr_metrics=True
    )
    model.summary()
    callbacks = _build_callbacks(fn_args.serving_model_dir)

    model.fit(
        train_dataset,
        steps_per_epoch=fn_args.train_steps,
        validation_data=eval_dataset,
        validation_steps=fn_args.eval_steps,
        epochs=NUM_EPOCHS,
        callbacks=callbacks,
    )

    signatures = {
        "serving_default": _get_serve_tf_examples_fn(
            model, tf_transform_output
        ).get_concrete_function(
            tf.TensorSpec(shape=[None], dtype=tf.string, name="examples")
        )
    }

    model.save(
        fn_args.serving_model_dir,
        save_format="tf",
        signatures=signatures,
    )

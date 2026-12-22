"""TFX Tuner module using KerasTuner for Credit Risk Prediction."""

from typing import Any, NamedTuple

import keras_tuner as kt
import tensorflow as tf
import tensorflow_transform as tft
from tfx.components.trainer.fn_args_utils import FnArgs

from modules.model_utils import (
    ModelHyperparams,
    build_wide_and_deep_model,
    input_fn,
)

TunerFnResult = NamedTuple(
    "TunerFnResult",
    [
        ("tuner", kt.engine.base_tuner.BaseTuner),
        ("fit_kwargs", dict),
    ],
)

TUNER_EPOCHS = 12
MAX_TRIALS = 8


def _model_builder(hyperparams: kt.HyperParameters) -> tf.keras.Model:
    """Sample hyperparameters and construct the Wide & Deep model."""
    sampled = ModelHyperparams(
        num_layers=hyperparams.Int("num_layers", min_value=2, max_value=4, step=1),
        dense_units=hyperparams.Choice("dense_units", values=[64, 96, 128, 160]),
        dropout_rate=hyperparams.Choice("dropout_rate", values=[0.1, 0.2, 0.3]),
        learning_rate=hyperparams.Choice(
            "learning_rate", values=[1e-2, 3e-3, 1e-3, 5e-4]
        ),
    )
    return build_wide_and_deep_model(sampled, include_pr_metrics=False)


def tuner_fn(fn_args: FnArgs) -> Any:
    """TFX Tuner entry point returning a KerasTuner instance and fit kwargs.

    Args:
        fn_args: TFX FnArgs containing transformed file paths and metadata.

    Returns:
        TunerFnResult pairing a RandomSearch tuner with dataset fit arguments.
    """
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_graph_path)

    train_dataset = input_fn(
        fn_args.train_files, tf_transform_output, num_epochs=TUNER_EPOCHS
    )
    eval_dataset = input_fn(
        fn_args.eval_files, tf_transform_output, num_epochs=TUNER_EPOCHS
    )

    tuner = kt.RandomSearch(
        hypermodel=_model_builder,
        objective=kt.Objective("val_auc", direction="max"),
        max_trials=MAX_TRIALS,
        seed=42,
        directory=fn_args.working_dir,
        project_name="credit_risk_tuning",
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
    )

    return TunerFnResult(
        tuner=tuner,
        fit_kwargs={
            "x": train_dataset,
            "validation_data": eval_dataset,
            "steps_per_epoch": fn_args.train_steps,
            "validation_steps": fn_args.eval_steps,
            "epochs": TUNER_EPOCHS,
            "callbacks": [early_stopping],
        },
    )

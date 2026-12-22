"""TFX components initializer for the Credit Risk Prediction pipeline."""

from dataclasses import dataclass
from typing import List

import tensorflow_model_analysis as tfma
from tfx.components import (
    CsvExampleGen,
    Evaluator,
    ExampleValidator,
    Pusher,
    SchemaGen,
    StatisticsGen,
    Trainer,
    Transform,
    Tuner,
)
from tfx.dsl.components.common.resolver import Resolver
from tfx.dsl.input_resolution.strategies.latest_blessed_model_strategy import (
    LatestBlessedModelStrategy,
)
from tfx.proto import example_gen_pb2, pusher_pb2, trainer_pb2
from tfx.types import Channel
from tfx.types.standard_artifacts import Model, ModelBlessing

from modules.constants import LABEL_KEY


@dataclass
class PipelineConfig:
    """Configuration container for initializing TFX pipeline components."""

    data_dir: str
    transform_module: str
    tuner_module: str
    trainer_module: str
    serving_model_dir: str
    train_steps: int = 200
    eval_steps: int = 50


def _build_eval_config() -> tfma.EvalConfig:
    """Create the TensorFlow Model Analysis evaluation and blessing config."""
    overall_slice = tfma.SlicingSpec()
    slicing_specs = [
        overall_slice,
        tfma.SlicingSpec(feature_keys=["loan_grade"]),
        tfma.SlicingSpec(feature_keys=["person_home_ownership"]),
        tfma.SlicingSpec(feature_keys=["cb_person_default_on_file"]),
    ]

    overall_acc_threshold = tfma.PerSliceMetricThreshold(
        slicing_specs=[overall_slice],
        threshold=tfma.MetricThreshold(
            value_threshold=tfma.GenericValueThreshold(
                lower_bound={"value": 0.85}
            ),
            change_threshold=tfma.GenericChangeThreshold(
                direction=tfma.MetricDirection.HIGHER_IS_BETTER,
                absolute={"value": -1e-4},
            ),
        ),
    )

    overall_auc_threshold = tfma.PerSliceMetricThreshold(
        slicing_specs=[overall_slice],
        threshold=tfma.MetricThreshold(
            value_threshold=tfma.GenericValueThreshold(
                lower_bound={"value": 0.85}
            ),
            change_threshold=tfma.GenericChangeThreshold(
                direction=tfma.MetricDirection.HIGHER_IS_BETTER,
                absolute={"value": -1e-4},
            ),
        ),
    )

    metrics_specs = [
        tfma.MetricsSpec(
            metrics=[
                tfma.MetricConfig(class_name="ExampleCount"),
                tfma.MetricConfig(class_name="Precision"),
                tfma.MetricConfig(class_name="Recall"),
                tfma.MetricConfig(class_name="TruePositives"),
                tfma.MetricConfig(class_name="FalsePositives"),
                tfma.MetricConfig(class_name="TrueNegatives"),
                tfma.MetricConfig(class_name="FalseNegatives"),
                tfma.MetricConfig(
                    class_name="BinaryAccuracy",
                    per_slice_thresholds=[overall_acc_threshold],
                ),
                tfma.MetricConfig(
                    class_name="AUC",
                    per_slice_thresholds=[overall_auc_threshold],
                ),
            ]
        )
    ]

    return tfma.EvalConfig(
        model_specs=[tfma.ModelSpec(label_key=LABEL_KEY)],
        slicing_specs=slicing_specs,
        metrics_specs=metrics_specs,
    )


def init_components(config: PipelineConfig) -> List[object]:
    """Initialize all TFX components for the Credit Risk ML pipeline.

    Includes ExampleGen, StatisticsGen, SchemaGen, ExampleValidator,
    Transform, Tuner, Trainer, Resolver, Evaluator, and Pusher.

    Args:
        config: PipelineConfig containing paths and training step counts.

    Returns:
        Ordered list of configured TFX component instances.
    """
    output_config = example_gen_pb2.Output(
        split_config=example_gen_pb2.SplitConfig(
            splits=[
                example_gen_pb2.SplitConfig.Split(name="train", hash_buckets=8),
                example_gen_pb2.SplitConfig.Split(name="eval", hash_buckets=2),
            ]
        )
    )

    example_gen = CsvExampleGen(
        input_base=config.data_dir,
        output_config=output_config,
    )

    statistics_gen = StatisticsGen(
        examples=example_gen.outputs["examples"],
    )

    schema_gen = SchemaGen(
        statistics=statistics_gen.outputs["statistics"],
    )

    example_validator = ExampleValidator(
        statistics=statistics_gen.outputs["statistics"],
        schema=schema_gen.outputs["schema"],
    )

    transform = Transform(
        examples=example_gen.outputs["examples"],
        schema=schema_gen.outputs["schema"],
        module_file=config.transform_module,
    )

    tuner = Tuner(
        module_file=config.tuner_module,
        examples=transform.outputs["transformed_examples"],
        transform_graph=transform.outputs["transform_graph"],
        schema=schema_gen.outputs["schema"],
        train_args=trainer_pb2.TrainArgs(
            splits=["train"], num_steps=config.train_steps
        ),
        eval_args=trainer_pb2.EvalArgs(
            splits=["eval"], num_steps=config.eval_steps
        ),
    )

    trainer = Trainer(
        module_file=config.trainer_module,
        examples=transform.outputs["transformed_examples"],
        transform_graph=transform.outputs["transform_graph"],
        schema=schema_gen.outputs["schema"],
        hyperparameters=tuner.outputs["best_hyperparameters"],
        train_args=trainer_pb2.TrainArgs(
            splits=["train"], num_steps=config.train_steps
        ),
        eval_args=trainer_pb2.EvalArgs(
            splits=["eval"], num_steps=config.eval_steps
        ),
    )

    model_resolver = Resolver(
        strategy_class=LatestBlessedModelStrategy,
        model=Channel(type=Model),
        model_blessing=Channel(type=ModelBlessing),
    ).with_id("latest_blessed_model_resolver")

    evaluator = Evaluator(
        examples=example_gen.outputs["examples"],
        model=trainer.outputs["model"],
        baseline_model=model_resolver.outputs["model"],
        eval_config=_build_eval_config(),
    )

    pusher = Pusher(
        model=trainer.outputs["model"],
        model_blessing=evaluator.outputs["blessing"],
        push_destination=pusher_pb2.PushDestination(
            filesystem=pusher_pb2.PushDestination.Filesystem(
                base_directory=config.serving_model_dir
            )
        ),
    )

    return [
        example_gen,
        statistics_gen,
        schema_gen,
        example_validator,
        transform,
        tuner,
        trainer,
        model_resolver,
        evaluator,
        pusher,
    ]

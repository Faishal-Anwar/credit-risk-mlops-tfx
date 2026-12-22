"""Local Apache Beam orchestrator for the Credit Risk TFX pipeline."""

import os
from typing import List

from absl import logging
from tfx.orchestration import metadata, pipeline
from tfx.orchestration.beam.beam_dag_runner import BeamDagRunner

from modules.components import PipelineConfig, init_components

PIPELINE_NAME = "anwarfaishal86-pipeline"
DATA_ROOT = "data"
TRANSFORM_MODULE_FILE = "modules/transform.py"
TUNER_MODULE_FILE = "modules/tuner.py"
TRAINER_MODULE_FILE = "modules/trainer.py"

OUTPUT_BASE = PIPELINE_NAME
SERVING_MODEL_DIR = "serving_model_dir"
PIPELINE_ROOT = os.path.abspath(OUTPUT_BASE)
METADATA_PATH = os.path.join(PIPELINE_ROOT, "metadata.sqlite")


def init_local_pipeline(
    components: List[object],
    pipeline_root: str,
) -> pipeline.Pipeline:
    """Create a local TFX Pipeline configured for Apache Beam execution.

    Args:
        components: List of TFX components to execute.
        pipeline_root: Directory storing all component artifacts and metadata.

    Returns:
        Configured TFX Pipeline ready for BeamDagRunner.
    """
    logging.info("Pipeline root set to: %s", pipeline_root)
    beam_args = [
        "--direct_running_mode=in_memory",
        "--direct_num_workers=1",
    ]

    return pipeline.Pipeline(
        pipeline_name=PIPELINE_NAME,
        pipeline_root=pipeline_root,
        components=components,
        enable_cache=True,
        metadata_connection_config=metadata.sqlite_metadata_connection_config(
            METADATA_PATH
        ),
        beam_pipeline_args=beam_args,
    )


def main() -> None:
    """Execute the end-to-end Credit Risk TFX pipeline with Apache Beam."""
    logging.set_verbosity(logging.INFO)

    config = PipelineConfig(
        data_dir=os.path.abspath(DATA_ROOT),
        transform_module=os.path.abspath(TRANSFORM_MODULE_FILE),
        tuner_module=os.path.abspath(TUNER_MODULE_FILE),
        trainer_module=os.path.abspath(TRAINER_MODULE_FILE),
        serving_model_dir=os.path.abspath(SERVING_MODEL_DIR),
        train_steps=200,
        eval_steps=50,
    )

    components = init_components(config)
    tfx_pipeline = init_local_pipeline(components, PIPELINE_ROOT)
    BeamDagRunner().run(tfx_pipeline)


if __name__ == "__main__":
    main()

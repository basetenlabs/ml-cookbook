from truss_train import definitions, WeightsSource
from truss.base import truss_config

BASE_IMAGE = "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel"
PROJECT_NAME = "VoxCPM2 FlowTTS-GRPO"

INIT_MODEL = "openbmb/VoxCPM2"
INIT_MODEL_MOUNT = f"/app/models/{INIT_MODEL}"

# Rollouts (autoregressive TTS + three reward models) dominate wall-clock, and every
# GPU generates its own share, so GPUs scale samples per update almost linearly. The
# paper trained on 8 GPUs; set GPU_COUNT=1 and NUM_ITERS=2 in run.sh for a cheap smoke run.
GPU_COUNT = 8

training_runtime = definitions.Runtime(
    start_commands=["/bin/sh -c 'chmod +x ./run.sh && ./run.sh'"],
    environment_variables={
        "HF_TOKEN": definitions.SecretReference(name="hf_access_token"),
        "HF_HUB_ENABLE_HF_TRANSFER": "true",
        # Optional: log to Weights & Biases. Add a `wandb_api_key` secret first.
        # "WANDB_API_KEY": definitions.SecretReference(name="wandb_api_key"),
        # "WANDB_PROJECT": "voxcpm2-flowtts-grpo",
        "INIT_MODEL_PATH": INIT_MODEL_MOUNT,
        "NUM_GPUS": str(GPU_COUNT),
    },
    cache_config=definitions.CacheConfig(
        enabled=True,
    ),
    checkpointing_config=definitions.CheckpointingConfig(
        enabled=True,
    ),
)

training_compute = definitions.Compute(
    node_count=1,
    accelerator=truss_config.AcceleratorSpec(
        accelerator=truss_config.Accelerator.H100,
        count=GPU_COUNT,
    ),
)

training_job = definitions.TrainingJob(
    image=definitions.Image(base_image=BASE_IMAGE),
    compute=training_compute,
    runtime=training_runtime,
    weights=[
        WeightsSource(
            source=f"hf://{INIT_MODEL}",
            mount_location=INIT_MODEL_MOUNT,
        ),
    ],
)

training_project = definitions.TrainingProject(
    name=PROJECT_NAME, job=training_job
)

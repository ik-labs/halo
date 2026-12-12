"""Build the training games and train the adapter on Modal.

    modal run fairplay/modal_train.py::build_data --games 1500
    modal run fairplay/modal_train.py::train --max-steps 5      # smoke run
    modal run fairplay/modal_train.py::train                    # the full run

Everything is kept on the Modal volume ``fairplay-halo``. Nothing is uploaded anywhere else.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
CONFIG = "fairplay/configs/sft-gptoss-20b-legal-lora.yaml"
ROOT = "/mnt/halo"
HERE = Path(__file__).resolve().parent

app = modal.App("fairplay-halo")
volume = modal.Volume.from_name("fairplay-halo", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
        }
    )
    .add_local_dir(str(HERE), "/workspace/fairplay", ignore=["**/__pycache__", "tests"])
)


def _prepare() -> None:
    for name in ("hf/datasets", "tmp", "checkpoints", "data"):
        (Path(ROOT) / name).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")


@app.function(image=image, volumes={ROOT: volume}, cpu=8, timeout=3600)
def build_data(games: int = 1500) -> int:
    _prepare()
    command = [sys.executable, "-m", "fairplay.sft_data", "--out", f"{ROOT}/data/fairplay-sft", "--games", str(games)]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=image, gpu="B200", volumes={ROOT: volume}, timeout=4 * 3600)
def train(max_steps: int = 0) -> int:
    _prepare()
    command = ["halo", "launch", "sft", CONFIG, "-n", "1", "--report_to=none"]
    if max_steps:
        command += [f"--max_steps={max_steps}", "--save_steps=1000000", "--eval_strategy=no"]
        command += [f"--output_dir={ROOT}/checkpoints/fairplay-smoke"]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code

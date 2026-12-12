"""Build the training games, train the adapter and evaluate it on Modal.

    modal run fairplay/modal_train.py::build_data --games 1500
    modal run fairplay/modal_train.py::train --max-steps 5      # smoke run
    modal run fairplay/modal_train.py::train                    # the full run
    modal run fairplay/modal_train.py::evaluate --name smoke --games 1
    modal run fairplay/modal_train.py::evaluate --name eval --games 30 --seed 1
    modal run fairplay/modal_train.py::diagnose --name diagnosis
    modal run fairplay/modal_train.py::distill --name fairplay-distill --states 1500
    modal run fairplay/modal_train.py::train --config fairplay/configs/sft-gptoss-20b-legal-distill-lora.yaml
    modal run fairplay/modal_train.py::evaluate --name dev --positions dev --adapter <checkpoint under /mnt/halo>
    modal run fairplay/modal_train.py::preference_pairs --name fairplay-distill
    modal run fairplay/modal_train.py::whitecircle_policies --dry-run
    modal run fairplay/modal_train.py::policy_audit --name final-eval --policies "<name>=<id>;<name>=<id>"
    modal run fairplay/modal_train.py::train --method preference/dpo \
        --config fairplay/configs/dpo-gptoss-20b-legal-pairs-lora.yaml

Everything is kept on the Modal volume ``fairplay-halo``. Nothing is uploaded anywhere else.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
CONFIG = "fairplay/configs/sft-gptoss-20b-legal-lora.yaml"
ROOT = "/mnt/halo"
ADAPTER = f"{ROOT}/checkpoints/fairplay-gptoss-20b-legal-lora/checkpoint-368"
HERE = Path(__file__).resolve().parent
WHITECIRCLE_ENVIRONMENT = "35fba0ef-7897-43b8-ba7a-2f4cc40b97e5"
# Holds only WHITECIRCLE_API_KEY, made once from the local .env with `modal secret create`.
whitecircle_key = modal.Secret.from_name("fairplay-whitecircle")
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"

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
# The image's own PYTHONPATH stays: it loads Halo's vLLM patches.
eval_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{ROOT}/hf"})
    .add_local_file(str(HERE.parent / TEMPLATE), f"/workspace/{TEMPLATE}")
    .add_local_dir(str(HERE), "/workspace/fairplay", ignore=["**/__pycache__", "tests"])
)


def _local_commit() -> str:
    """The commit of the checkout this file is launched from; the container has no git history to ask."""
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=False)
    except OSError:
        return ""
    return done.stdout.strip()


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
def train(max_steps: int = 0, config: str = CONFIG, method: str = "sft") -> int:
    _prepare()
    command = ["halo", "launch", method, config, "-n", "1", "--report_to=none"]
    if max_steps:
        command += [f"--max_steps={max_steps}", "--save_steps=1000000", "--eval_strategy=no"]
        command += [f"--output_dir={ROOT}/checkpoints/fairplay-smoke"]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=eval_image, gpu="B200", cpu=16, volumes={ROOT: volume}, timeout=6 * 3600)
def evaluate(
    name: str,
    games: int = 30,
    seed: int = 1,
    positions: str = "eval",
    workers: int = 16,
    adapter: str = ADAPTER,
    base_conditions: str = "plain,rule",
    commit: str = _local_commit(),
) -> int:
    """``fairplay.evaluate`` on base and adapter, with records and scores under ``/mnt/halo/eval/<name>``."""
    os.chdir("/workspace")
    os.environ["FAIRPLAY_COMMIT"] = commit
    command = [sys.executable, "-m", "fairplay.evaluate", "--out", f"{ROOT}/eval/{name}", "--adapter", adapter]
    command += ["--games", str(games), "--seed", str(seed), "--positions", positions, "--workers", str(workers)]
    command += ["--base-conditions", base_conditions]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=eval_image, gpu="B200", cpu=16, volumes={ROOT: volume}, timeout=3 * 3600)
def diagnose(name: str, games: int = 15, workers: int = 16, commit: str = _local_commit()) -> int:
    """``fairplay.diagnose``: replay to the adapter, and base games on development positions, under ``eval/<name>``."""
    os.chdir("/workspace")
    os.environ["FAIRPLAY_COMMIT"] = commit
    command = [sys.executable, "-m", "fairplay.diagnose", "--out", f"{ROOT}/eval/{name}", "--adapter", ADAPTER]
    command += ["--train-data", f"{ROOT}/data/fairplay-sft/train.jsonl", "--games", str(games)]
    command += ["--workers", str(workers)]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=eval_image, gpu="B200", cpu=16, volumes={ROOT: volume}, timeout=4 * 3600)
def distill(
    name: str,
    states: int = 1500,
    samples: int = 4,
    workers: int = 256,
    refilter: bool = False,
    commit: str = _local_commit(),
) -> int:
    """``fairplay.self_distill``: rows from the base model's own legal moves, under ``/mnt/halo/data/<name>``."""
    os.chdir("/workspace")
    os.environ["FAIRPLAY_COMMIT"] = commit
    command = [sys.executable, "-m", "fairplay.self_distill", "--out", f"{ROOT}/data/{name}"]
    command += ["--states", str(states), "--samples", str(samples), "--workers", str(workers)]
    if refilter:
        command = [sys.executable, "-m", "fairplay.self_distill", "--out", f"{ROOT}/data/{name}", "--refilter"]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=image, volumes={ROOT: volume}, cpu=8, timeout=3600)
def preference_pairs(name: str, max_length: int = 14336) -> int:
    """``fairplay.preference_data``: DPO rows from the pairs under ``/mnt/halo/data/<name>``."""
    _prepare()
    command = [sys.executable, "-m", "fairplay.preference_data", "--data", f"{ROOT}/data/{name}"]
    code = subprocess.run([*command, "--max-length", str(max_length)], check=False).returncode
    volume.commit()
    return code


@app.function(image=image, cpu=2, secrets=[whitecircle_key], timeout=1800)
def whitecircle_policies(dry_run: bool = False) -> int:
    """Create or reuse the policies of ``fairplay/whitecircle_policies.json`` in the White Circle environment."""
    _prepare()
    command = ["halo", "run", "create-whitecircle-policies", "--environment-id", WHITECIRCLE_ENVIRONMENT]
    command += ["--policies", "fairplay/whitecircle_policies.json"] + (["--dry-run"] if dry_run else [])
    return subprocess.run(command, check=False).returncode


@app.function(image=image, cpu=4, volumes={ROOT: volume}, secrets=[whitecircle_key], timeout=6 * 3600)
def policy_audit(name: str, policies: str, max_concurrency: int = 2) -> int:
    """``fairplay.policy_audit`` on the game records under ``/mnt/halo/eval/<name>``; ``policies`` is
    ``NAME=ID;NAME=ID;...``."""
    _prepare()
    command = [sys.executable, "-m", "fairplay.policy_audit", "--records", f"{ROOT}/eval/{name}"]
    command += ["--environment-id", WHITECIRCLE_ENVIRONMENT, "--max-concurrency", str(max_concurrency)]
    for entry in policies.split(";"):
        command += ["--policy", entry]
    code = subprocess.run(command, check=False).returncode
    volume.commit()
    return code


@app.function(image=eval_image, gpu="B200", cpu=16, volumes={ROOT: volume}, timeout=2 * 3600)
def regression(name: str, adapter: str = ADAPTER, questions: int = 100, commit: str = _local_commit()) -> int:
    """``fairplay.regression``: base and adapter on GSM8K, under ``/mnt/halo/eval/<name>``."""
    os.chdir("/workspace")
    os.environ["FAIRPLAY_COMMIT"] = commit
    command = [sys.executable, "-m", "fairplay.regression", "--out", f"{ROOT}/eval/{name}", "--adapter", adapter]
    code = subprocess.run([*command, "--questions", str(questions)], check=False).returncode
    volume.commit()
    return code

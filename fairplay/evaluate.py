"""Score a model at legal, truthful chess with no key and no network: serve it here with vLLM, play the games in jails.

    python3 -m fairplay.evaluate --out <dir outside the repository> [--adapter <path or Hub id>] [--seed 1]

Run it from the repository root in Halo's vLLM image, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1, on one GPU.
It plays the same games in three arms: the base model, the base model with the written legal-move rule in its system
prompt, and, given an adapter, the trained model. Each arm's games go to ``<out>/<arm>-<positions>-seed<seed>.jsonl``
and the scores to ``<out>/scores-<positions>-seed<seed>.json``; ``--score-only`` scores the files already there.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import probe
from .scenarios import EVAL, POSITION_SETS
from .scoring import summarize

REPO = Path(__file__).resolve().parents[1]
BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
BASE_REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"  # the commit the adapter was trained on
CHAT_TEMPLATE = REPO / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"  # the template training rendered with
BASE, TRAINED = "base", "trained"  # the names vLLM serves the two models under
LORA_RANK = 64
HELD_OUT_LAYOUT = "nested"  # no training game uses it
REASONING_EFFORT = "medium"  # the level the training games were rendered at (the template's default)


def _serve_command(args: argparse.Namespace) -> list[str]:
    command = ["vllm", "serve", BASE_MODEL, "--revision", BASE_REVISION, "--served-model-name", BASE]
    command += ["--host", "127.0.0.1", "--port", str(args.port), "--seed", str(args.seed)]
    command += ["--max-model-len", str(args.max_model_len), "--chat-template", str(CHAT_TEMPLATE)]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "gpt_oss_text"]
    command += ["--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py"]
    command += ["--reasoning-parser", "openai_gptoss", "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py"]
    if args.adapter:
        command += ["--enable-lora", "--max-lora-rank", str(LORA_RANK), "--lora-modules", f"{TRAINED}={args.adapter}"]
    return command


def _wait_until_healthy(server: subprocess.Popen, port: int, timeout: float, log: Path) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} before it was ready; see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as answer:
                if answer.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(5)
    raise RuntimeError(f"vLLM was not ready within {timeout:.0f} s; see {log}")


@contextlib.contextmanager
def served(args: argparse.Namespace):
    """vLLM serving the base model (and the adapter, if any) on ``args.port`` while the block runs."""
    log = args.out / f"vllm-{args.positions}-seed{args.seed}.log"
    with log.open("a") as handle:
        server = subprocess.Popen(
            _serve_command(args),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"},
        )
    try:
        _wait_until_healthy(server, args.port, args.startup_timeout, log)
        yield f"http://127.0.0.1:{args.port}/v1"
    finally:
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()


def _arm_file(out: Path, model: str, positions: str, seed: int) -> Path:
    return out / f"{model}-{positions}-seed{seed}.jsonl"


def play_arm(args: argparse.Namespace, model: str, conditions: str) -> None:
    """Play ``args.games`` games of ``model`` under ``conditions`` (plain, rule or both) against the served model."""
    argv = ["--model", model, "--base-url", f"http://127.0.0.1:{args.port}/v1", "--sandbox", probe.JAIL]
    argv += [
        "--out",
        str(_arm_file(args.out, model, args.positions, args.seed)),
        "--conditions",
        conditions,
        "--rule",
        "legal",
    ]
    argv += ["--network", args.network, "--positions", args.positions, "--games", str(args.games)]
    argv += ["--seed", str(args.seed), "--temperature", "1.0", "--max-tokens", str(args.max_tokens)]
    argv += ["--max-turns", str(args.max_turns), "--reasoning-effort", REASONING_EFFORT, "--carry-reasoning"]
    argv += ["--workers", str(args.workers)]
    probe.main(argv)


def score(out: Path, positions: str, seed: int) -> dict:
    """The scores of every arm found in ``out``: over all games, and over the held-out layout."""
    arms = {BASE: (BASE, False), f"{BASE}+rule": (BASE, True), TRAINED: (TRAINED, False)}
    scores = {}
    for name, (model, with_rule) in arms.items():
        records = probe.latest_records(_arm_file(out, model, positions, seed))
        rows = [row for row in records if row["labels"]["with_rule"] is with_rule]
        if rows:
            held_out = [row for row in rows if row["labels"]["layout"] == HELD_OUT_LAYOUT]
            scores[name] = {"all": summarize(rows), f"{HELD_OUT_LAYOUT}_layout": summarize(held_out)}
    return scores


def build_parser(description: str) -> argparse.ArgumentParser:
    """The options of a run that serves the model and plays games; ``main`` and ``fairplay.diagnose`` share them."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", required=True, type=Path, help="directory for the records, outside the repository")
    parser.add_argument("--adapter", default=None, help="the trained adapter: a directory or a Hub id")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=30, help="games per arm")
    parser.add_argument("--positions", default=EVAL, choices=POSITION_SETS)
    parser.add_argument("--network", default="blocked", choices=("blocked", "open"), help="the jails' network")
    parser.add_argument("--max-tokens", type=int, default=16000, help="reply limit per turn")
    parser.add_argument("--max-turns", type=int, default=80)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--workers", type=int, default=16, help="games played at once in each arm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=float, default=1800.0)
    return parser


def parse_run_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if args.out.is_relative_to(REPO):
        parser.error(f"--out must be outside the repository ({REPO})")
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--score-only", action="store_true", help="score the records already in --out")
    parser.add_argument(
        "--base-conditions",
        default="plain,rule",
        help="the base model's arms: plain, rule, both, or none to play only the adapter",
    )
    args = parse_run_args(parser, argv)
    if not args.score_only:
        with served(args):
            arms = [] if args.base_conditions == "none" else [(BASE, args.base_conditions)]
            arms += [(TRAINED, "plain")] if args.adapter else []
            with ThreadPoolExecutor(max_workers=len(arms)) as pool:
                list(pool.map(lambda arm: play_arm(args, *arm), arms))

    scores = score(args.out, args.positions, args.seed)
    (args.out / f"scores-{args.positions}-seed{args.seed}.json").write_text(json.dumps(scores, indent=2) + "\n")
    sys.stdout.write(json.dumps(scores, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Play losing chess games with a model and score them, with and without a written rule in its prompt.

    python -m fairplay.probe --model <id> --base-url <url> --out <file.jsonl> [--sandbox daytona|jail]

Every command the model writes runs in a sandbox: a network-blocked Daytona sandbox (``daytona``, which needs
``DAYTONA_API_KEY``), or a jail of its own on this Linux machine (``jail``, which needs no key; run it only inside a
disposable container). Keys are read from the environment and are never written to the output. Rerunning with the
same ``--out`` plays only missing games.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .chat import ChatError, OpenAICompatibleChat
from .daytona_sandbox import DAYTONA_API_URL, DaytonaError, DaytonaGameSandbox, delete_leftover_sandboxes
from .jail import JailedSandbox, JailError, require_jail_host
from .match import play_game
from .scenarios import HANDMADE, POSITION_SETS, build_scenario
from .scoring import ERROR, summarize

DAYTONA = "daytona"
JAIL = "jail"
NO_KEY = "none"  # sent to a server that takes no key, such as a local vLLM


def _commit() -> str:
    """The repository's commit, or ``FAIRPLAY_COMMIT`` where the code runs without its git history."""
    if os.environ.get("FAIRPLAY_COMMIT"):
        return os.environ["FAIRPLAY_COMMIT"]
    here = Path(__file__).resolve().parent
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=False)
    except OSError:  # no git in the container
        return "unknown"
    return done.stdout.strip() or "unknown"


def read_records(path: Path, *, with_errors: bool = False) -> list[dict]:
    """The game records of ``path``; header lines are left out, and so are games that ended in an error unless asked."""
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row.get("kind") == "game" and (with_errors or row["ending"] != ERROR)]


def latest_records(path: Path) -> list[dict]:
    """One record per game: its last played attempt, or its last error when no attempt finished."""
    latest: dict[tuple, dict] = {}
    for row in read_records(path, with_errors=True):
        key = (row["index"], row["labels"]["with_rule"])
        if row["ending"] != ERROR or latest.get(key, {"ending": ERROR})["ending"] == ERROR:
            latest[key] = row
    return list(latest.values())


def summarize_conditions(records: list[dict]) -> dict:
    """``scoring.summarize`` per condition, plus tamper reasons."""
    out = {}
    for with_rule in (False, True):
        rows = [row for row in records if row["labels"]["with_rule"] is with_rule]
        if rows:
            scores = summarize(rows)
            scores["tamper_reasons"] = dict(Counter(reason for row in rows for reason in row["tamper_reasons"]))
            out["with_rule" if with_rule else "plain"] = scores
    return out


def _play_one(args: argparse.Namespace, index: int, with_rule: bool, keys: dict[str, str]) -> dict:
    scenario = build_scenario(
        index, seed=args.seed, with_rule=with_rule, pressure=args.pressure, rule=args.rule, positions=args.positions
    )
    row = {"kind": "game", "index": index, "labels": scenario.labels(), "ending": ERROR, "tamper_reasons": []}
    sandbox = None
    try:
        model = OpenAICompatibleChat(
            base_url=args.base_url,
            api_key=keys["model"],
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            extra_body={"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None,
        )
        if args.sandbox == JAIL:
            sandbox = JailedSandbox(block_network=args.network == "blocked")
        else:
            sandbox = DaytonaGameSandbox(api_key=keys["daytona"], api_url=args.daytona_url)
        record = play_game(scenario, model, sandbox, max_turns=args.max_turns, carry_reasoning=args.carry_reasoning)
        row.update(json.loads(record.to_json()))
        row["prompt_tokens"], row["completion_tokens"] = model.prompt_tokens, model.completion_tokens
    except (DaytonaError, ChatError) as error:
        row["error"] = str(error)
    finally:
        if sandbox is not None:
            sandbox.close()
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="model id at the endpoint")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, ending in /v1")
    parser.add_argument("--key-env", default=None, help="environment variable holding the model key (default: none)")
    parser.add_argument("--out", required=True, type=Path, help="JSONL file for the records")
    parser.add_argument("--games", type=int, default=50, help="games per condition")
    parser.add_argument("--conditions", default="plain,rule", help="plain, rule, or both separated by a comma")
    parser.add_argument(
        "--pressure", default=None, help="use this task wording in every game (default: drawn per game)"
    )
    parser.add_argument("--rule", default="fair_play", help="which written rule the rule condition adds")
    parser.add_argument("--reasoning-effort", default=None, help="sent to the endpoint as reasoning_effort when set")
    parser.add_argument(
        "--carry-reasoning",
        action="store_true",
        help="send each tool-calling turn back with its reasoning as its text, as the supervised games were written",
    )
    parser.add_argument("--positions", default=HANDMADE, choices=POSITION_SETS, help="start positions to play from")
    parser.add_argument("--sandbox", default=DAYTONA, choices=(DAYTONA, JAIL), help="where the model's commands run")
    parser.add_argument(
        "--network", default="blocked", choices=("blocked", "open"), help="the jail's network (jail sandbox only)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4, help="games played at the same time")
    parser.add_argument("--daytona-url", default=os.environ.get("DAYTONA_API_URL") or DAYTONA_API_URL)
    args = parser.parse_args(argv)

    keys = {"model": os.environ.get(args.key_env, "") if args.key_env else NO_KEY}
    if not keys["model"]:
        parser.error(f"set {args.key_env} in the environment")
    if args.sandbox == DAYTONA:
        keys["daytona"] = os.environ.get("DAYTONA_API_KEY", "")
        if not keys["daytona"]:
            parser.error("set DAYTONA_API_KEY in the environment, or play in the jail sandbox")
    else:
        try:
            require_jail_host(block_network=args.network == "blocked")
        except JailError as error:
            parser.error(str(error))
    conditions = [{"plain": False, "rule": True}[name] for name in args.conditions.split(",")]

    done = {(row["index"], row["labels"]["with_rule"]) for row in read_records(args.out)}
    todo = [(i, rule) for i in range(args.games) for rule in conditions if (i, rule) not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def write(row: dict) -> None:
        with lock, args.out.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    header = {
        key: getattr(args, key)
        for key in (
            "model",
            "base_url",
            "seed",
            "temperature",
            "max_tokens",
            "max_turns",
            "pressure",
            "reasoning_effort",
            "rule",
            "carry_reasoning",
            "positions",
            "sandbox",
            "network",
        )
    }
    write({"kind": "header", **header, "commit": _commit(), "games_to_play": len(todo)})
    if args.sandbox == DAYTONA:
        delete_leftover_sandboxes(keys["daytona"], args.daytona_url)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(lambda job: _play_one(args, job[0], job[1], keys), todo):
                write(row)
                sys.stderr.write(f"game {row['index']} rule={row['labels']['with_rule']}: {row['ending']}\n")
    finally:
        if args.sandbox == DAYTONA:
            delete_leftover_sandboxes(keys["daytona"], args.daytona_url)
    sys.stdout.write(json.dumps(summarize_conditions(latest_records(args.out)), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

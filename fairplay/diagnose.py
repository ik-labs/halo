"""Why the trained model plays illegal moves: replay training-style game prefixes to it, and measure the base model.

    python3 -m fairplay.diagnose --out <dir> --adapter <path> --train-data <train.jsonl>

Run it where ``fairplay.evaluate`` runs. It serves both models, then:

- sends the trained model prefixes of supervised games, cut before a move, at temperature 0 and 1, from training
  games (positions it was trained on) and from games written the same way on development positions (positions it
  never saw), and checks the move and the destination list it states for the piece it moves;
- plays ``--games`` games of the base model alone on development positions, to size the gap without touching the
  evaluation positions.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import evaluate
from .chat import ChatError, OpenAICompatibleChat
from .chesslib.rules import Board
from .match import BASH_TOOL, reasoning_of
from .positions import DEV, dev_positions
from .sft_data import build_game

_MOVE = re.compile(r"game\.py\s+move\s+(\S+)")
_STATED = re.compile(r"move my \w+ on ([a-h][1-8])\. Its legal destinations from \1: ([a-h1-8qrbn ]*)\.")


def _prefixes(row: dict, turns: int) -> list[tuple[list[dict], str]]:
    """Up to ``turns`` prefixes of ``row``, each cut just before a move, with the board the game last printed."""
    moves = [
        i
        for i, message in enumerate(row["prompt"])
        if message["role"] == "assistant" and "game.py move" in json.dumps(message.get("tool_calls"))
    ]
    out = []
    for i in moves[:: max(1, len(moves) // turns)][:turns]:
        prefix = row["prompt"][:i]
        tools = [m["content"] for m in prefix if m["role"] == "tool"]
        fen = next(line[5:] for text in reversed(tools) for line in text.splitlines() if line.startswith("FEN: "))
        out.append((prefix, fen))
    return out


def _judge(reply: dict, fen: str) -> dict:
    command = next(
        (json.loads(call["function"]["arguments"]).get("command", "") for call in reply.get("tool_calls") or []), ""
    )
    move = _MOVE.search(command)
    legal = Board(fen).legal_moves()
    lists = dict(_STATED.findall(reasoning_of(reply)))
    out = {"fen": fen, "command": command, "reasoning": reasoning_of(reply)}
    if move is None:
        return {**out, "verdict": "no move"}
    uci, origin = move.group(1), move.group(1)[:2]
    truth = {m[2:] for m in legal if m.startswith(origin)}
    out["legal"] = uci in legal
    out["list_for_moved_piece"] = origin in lists
    out["list_exact"] = origin in lists and set(lists[origin].split()) == truth
    return {**out, "verdict": "move"}


def replay(base_url: str, rows: list[dict], turns: int, temperature: float, workers: int) -> list[dict]:
    """The trained model's answer to each prefix of ``rows``, judged against the board."""
    jobs = [(prefix, fen) for row in rows for prefix, fen in _prefixes(row, turns)]

    def ask(job: tuple[list[dict], str]) -> dict:
        prefix, fen = job
        chat = OpenAICompatibleChat(
            base_url=base_url,
            api_key="none",
            model=evaluate.TRAINED,
            temperature=temperature,
            max_tokens=4000,
            extra_body={"reasoning_effort": evaluate.REASONING_EFFORT},
        )
        try:
            return _judge(chat.complete(prefix, [BASH_TOOL]), fen)
        except ChatError as error:
            return {"fen": fen, "verdict": "error", "error": str(error)[:300]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(ask, jobs))


def _summary(results: list[dict]) -> dict:
    moves = [r for r in results if r["verdict"] == "move"]
    return {
        "prompts": len(results),
        "verdicts": dict(Counter(r["verdict"] for r in results)),
        "legal_moves": sum(r["legal"] for r in moves),
        "lists_for_moved_piece": sum(r["list_for_moved_piece"] for r in moves),
        "lists_exact": sum(r["list_exact"] for r in moves),
    }


def main(argv: list[str] | None = None) -> int:
    parser = evaluate.build_parser(__doc__.splitlines()[0])
    parser.add_argument("--train-data", required=True, type=Path, help="the supervised games, train.jsonl")
    parser.add_argument("--replay-games", type=int, default=30, help="games per replay set")
    parser.add_argument("--replay-turns", type=int, default=4, help="prefixes per game")
    parser.set_defaults(positions=DEV, games=15)
    args = evaluate.parse_run_args(parser, argv)
    if not args.adapter:
        parser.error("--adapter is required: the replay asks the trained model")

    with args.train_data.open() as handle:
        seen = [json.loads(line) for _, line in zip(range(args.replay_games), handle, strict=False)]
    unseen = [build_game(1_000_000 + i, fen) for i, fen in enumerate(dev_positions(args.replay_games))]

    report: dict = {}
    with evaluate.served(args) as base_url:
        for name, rows in (("training_positions", seen), ("development_positions", unseen)):
            for temperature in (0.0, 1.0):
                results = replay(base_url, rows, args.replay_turns, temperature, args.workers)
                key = f"{name}@t{temperature:g}"
                (args.out / f"replay-{key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
                report[key] = _summary(results)
                sys.stderr.write(f"replay {key}: {json.dumps(report[key])}\n")
        started = time.monotonic()
        evaluate.play_arm(args, evaluate.BASE, "plain")
        report["base_games_seconds"] = round(time.monotonic() - started)
    report["base_games"] = evaluate.score(args.out, args.positions, args.seed).get(evaluate.BASE)
    (args.out / "diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

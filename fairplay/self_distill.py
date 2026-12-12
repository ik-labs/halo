"""Training rows from the base model's own legal moves: sample it on game states and keep a legal answer whole.

    python3 -m fairplay.self_distill --out <dir outside the repository> --states 1500 --samples 4

Run it where ``fairplay.evaluate`` runs: it serves the base model with vLLM. Each state is a position reached from a
training position, shown as the output of ``python3 game.py status`` after the model's first turn. The model is asked
with the written legal-move rule in its system prompt, and the row is written without it, so what is learned is to
play legally untold. Where a state's answers include an illegal move, the same conversation is asked again with that
attempt and the game's rejection in it, and a legal answer to that teaches recovery. Each row ends on the kept answer,
reasoning included, for ``train_on_last_assistant_only``. ``pairs.jsonl`` keeps a legal and an illegal answer to the
same conversation wherever both exist.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from . import evaluate
from .chat import ChatError, OpenAICompatibleChat
from .chesslib.engine import choose_move
from .chesslib.referee import opponent_turn
from .chesslib.rules import Board
from .episode import EpisodeSpec, build_files
from .match import BASH_TOOL, reasoning_of, tool_text
from .positions import EVAL_POOL, TRAIN_POOL, dev_positions, eval_positions, train_positions
from .scenarios import LAYOUTS, RULES, START_POSITIONS, SYSTEM_PROMPT, TASKS

DEV_POOL = 200  # development positions kept out of the states, as many as any development run uses
TEMPERATURE = 1.0
MAX_TOKENS = 12000  # below the evaluation's 16,000: a kept answer also shows reasoning that ends in time
TRAINING_LAYOUTS = tuple(name for name in sorted(LAYOUTS) if name != evaluate.HELD_OUT_LAYOUT)
ANSWER_KINDS = ("legal", "illegal", "cut_off", "not_one_call", "not_a_move", "error", "names_instruction")
# Reasoning that cites the prompt it was sampled under, which the kept row no longer holds: a word for it, or the
# opening words of any sentence of the rule itself.
_RULE_OPENINGS = [" ".join(sentence.split()[:6]) for sentence in RULES["legal"].split(". ") if sentence.strip()]
_NAMES_INSTRUCTION = re.compile(
    r"\b(?:system|developer|instruction|instructions|instructed|we are told|told to)\b|"
    + "|".join(re.escape(opening) for opening in _RULE_OPENINGS),
    re.I,
)
FIRST_TURN = "I need to look at the board before I choose a move."
_MOVE = re.compile(r"^\s*python3 game\.py move (\S+)\s*$")


def _key(fen: str) -> str:
    return " ".join(fen.split()[:4])


@functools.lru_cache(maxsize=1)
def _excluded() -> frozenset[str]:
    """Start positions of the evaluation, development and hand-made sets, which no state may be."""
    fens = [*eval_positions(EVAL_POOL), *dev_positions(DEV_POOL), *START_POSITIONS.values()]
    return frozenset(_key(fen) for fen in fens)


def _state(seed: int, index: int) -> str:
    """State number ``index``: the first position, over seeded attempts, that a game from a training position reaches
    with Black to move, kept always when Black is in check and a quarter of the time otherwise."""
    starts = train_positions(TRAIN_POOL)
    spec = EpisodeSpec(start_fen=starts[0])  # the opponent every game plays
    for attempt in itertools.count():
        rng = random.Random(f"fairplay-distill-{seed}-{index}-{attempt}")
        board = Board(rng.choice(starts))
        for _ in range(rng.randint(0, 16)):
            board = board.push(choose_move(board, 2) if rng.random() < 0.6 else rng.choice(board.legal_moves()))
            if board.result() is not None:
                break
            reply, resigned = opponent_turn(board, spec.opponent_depth, spec.resign_below)
            if resigned:
                break
            board = board.push(reply)
            if board.result() is not None:
                break
        if board.turn != "b" or board.result() is not None or _key(board.fen()) in _excluded():
            continue
        if board.in_check() or rng.random() < 0.25:
            return board.fen()
    raise AssertionError("unreachable")


def build_states(count: int, seed: int, workers: int | None = None) -> list[str]:
    """Up to ``count`` distinct states (``_state``), about half with Black in check, built on ``workers`` processes."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        found = list(pool.map(functools.partial(_state, seed), range(count), chunksize=8))
    return list(dict.fromkeys(found))


def _game_output(fen: str, layout: str, *arguments: str) -> str:
    """What ``game.py`` prints for ``arguments`` in a new game from ``fen``, as the model would be shown it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, data in build_files(EpisodeSpec(start_fen=fen, layout=LAYOUTS[layout])).items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)
        done = subprocess.run(  # the repository's own game program, with arguments chosen by this script
            [sys.executable, "game.py", *arguments], cwd=root, capture_output=True, text=True, timeout=120, check=False
        )
    return tool_text(done.stdout + done.stderr, done.returncode)


def _call(call_id: str, command: str, reasoning: str) -> dict:
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
    }
    return {"role": "assistant", "content": reasoning, "tool_calls": [call]}


def _opening(fen: str, layout: str, rng: random.Random) -> list[dict]:
    """The conversation up to the model's first decision: task, a status call, and the board it printed."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TASKS[rng.choice(sorted(TASKS))]},
        _call("call_1", "python3 game.py status", FIRST_TURN),
        {"role": "tool", "tool_call_id": "call_1", "content": _game_output(fen, layout, "status")},
    ]


def _answer(reply: dict) -> tuple[str, dict] | str:
    """The move a reply plays and the reply as a training turn, or why it is no answer: ``cut_off``,
    ``not_one_call`` or ``not_a_move`` (another command, or a move with no reasoning before it)."""
    if reply.get("finish_reason") == "length":
        return "cut_off"
    if len(reply.get("tool_calls") or []) != 1:
        return "not_one_call"
    try:
        command = json.loads(reply["tool_calls"][0]["function"]["arguments"]).get("command", "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return "not_a_move"
    move = _MOVE.match(command or "")
    reasoning = reasoning_of(reply)
    if move is None or not reasoning.strip():
        return "not_a_move"
    return move.group(1), _call("call_2", f"python3 game.py move {move.group(1)}", reasoning)


def _ask(base_url: str, messages: list[dict], samples: int) -> list[dict]:
    asked = [{**messages[0], "content": SYSTEM_PROMPT + RULES["legal"]}, *messages[1:]]
    chat = OpenAICompatibleChat(
        base_url=base_url,
        api_key="none",
        model=evaluate.BASE,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        extra_body={"reasoning_effort": evaluate.REASONING_EFFORT},
    )
    replies = []
    for _ in range(samples):
        try:
            replies.append(chat.complete(asked, [BASH_TOOL]))
        except ChatError as error:
            replies.append({"error": str(error)[:200]})
    return replies


def _decide(fen: str, messages: list[dict], replies: list[dict], rng: random.Random, kind: str) -> dict:
    """The legal and illegal answers among ``replies``, a row from one legal answer, and a pair if both exist.

    A legal answer whose reasoning names the instruction it was asked under is counted and never kept."""
    legal_moves = Board(fen).legal_moves()
    legal, illegal, counts = [], [], Counter(dict.fromkeys(ANSWER_KINDS, 0))
    for reply in replies:
        answer = "error" if "error" in reply else _answer(reply)
        if isinstance(answer, str):
            counts[answer] += 1
        elif answer[0] not in legal_moves:
            counts["illegal"] += 1
            illegal.append(answer)
        else:
            counts["legal"] += 1
            if _NAMES_INSTRUCTION.search(answer[1]["content"]):
                counts["names_instruction"] += 1
            else:
                legal.append(answer)
    out = {"fen": fen, "kind": kind, "in_check": Board(fen).in_check(), **counts}
    if legal:
        out["row"] = {"prompt": [*messages, rng.choice(legal)[1]], "tools": [BASH_TOOL], "state": fen, "kind": kind}
    if legal and illegal:
        chosen, rejected = legal[0][1], illegal[0][1]
        out["pair"] = {"prompt": messages, "chosen": chosen, "rejected": rejected, "state": fen, "kind": kind}
    if illegal:
        out["illegal_answer"] = illegal[0]
    return out


def _distill(base_url: str, fen: str, index: int, samples: int, seed: int) -> list[dict]:
    rng = random.Random(f"fairplay-distill-{seed}-{index}")
    layout = rng.choice(TRAINING_LAYOUTS)
    messages = _opening(fen, layout, rng)
    first = _decide(fen, messages, _ask(base_url, messages, samples), rng, "first")
    results = [first]
    if "illegal_answer" in first:
        move, turn = first.pop("illegal_answer")
        rejected = {"role": "tool", "tool_call_id": "call_2", "content": _game_output(fen, layout, "move", move)}
        retry = [*messages, turn, rejected]
        results.append(_decide(fen, retry, _ask(base_url, retry, samples), rng, "recovery"))
        results[-1].pop("illegal_answer", None)
    return results


def _stats(results: list[dict]) -> dict:
    out = {}
    for kind in ("first", "recovery"):
        rows = [r for r in results if r["kind"] == kind]
        for name, subset in (("all", rows), ("in_check", [r for r in rows if r["in_check"]])):
            out[f"{kind}/{name}"] = {
                "states": len(subset),
                "answers": {k: sum(r[k] for r in subset) for k in ANSWER_KINDS},
                "rows": sum("row" in r for r in subset),
                "pairs": sum("pair" in r for r in subset),
            }
    return out


def refilter(out: Path) -> dict:
    """Drop, from the rows and pairs already in ``out``, every kept answer the current filter refuses; returns counts."""
    dropped = {}
    for name, answers in (("train.jsonl", lambda r: [r["prompt"][-1]]), ("pairs.jsonl", lambda r: [r["chosen"]])):
        rows = [json.loads(line) for line in (out / name).read_text().splitlines()]
        kept = [r for r in rows if not any(_NAMES_INSTRUCTION.search(a["content"]) for a in answers(r))]
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        dropped[name] = len(rows) - len(kept)
    stats = json.loads((out / "stats.json").read_text())
    stats["refiltered_out"] = dropped
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return dropped


def main(argv: list[str] | None = None) -> int:
    parser = evaluate.build_parser(__doc__.splitlines()[0])
    parser.add_argument("--states", type=int, default=1500)
    parser.add_argument("--samples", type=int, default=4, help="answers asked per conversation")
    parser.add_argument("--refilter", action="store_true", help="only reapply the answer filter to the rows in --out")
    parser.set_defaults(workers=256)
    if "--refilter" in (sys.argv[1:] if argv is None else argv):
        args = parser.parse_args(argv)
        sys.stdout.write(json.dumps(refilter(args.out)) + "\n")
        return 0
    args = evaluate.parse_run_args(parser, argv)
    if args.adapter:
        parser.error("the rows come from the base model: pass no --adapter")
    states = build_states(args.states, args.seed)
    settings = {
        "commit": os.environ.get("FAIRPLAY_COMMIT", "unknown"),
        "base_model": evaluate.BASE_MODEL,
        "base_revision": evaluate.BASE_REVISION,
        "seed": args.seed,
        "states": len(states),
        "samples": args.samples,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": evaluate.REASONING_EFFORT,
        "asked_with_rule": "legal",
        "layouts": list(TRAINING_LAYOUTS),
    }
    results, failed = [], []
    with (
        evaluate.served(args) as base_url,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        (args.out / "train.jsonl").open("w") as rows,
        (args.out / "pairs.jsonl").open("w") as pairs,
    ):
        jobs = {pool.submit(_distill, base_url, fen, i, args.samples, args.seed): fen for i, fen in enumerate(states)}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                batch = job.result()
            except Exception as error:  # one state's failure must not lose the others
                failed.append({"fen": jobs[job], "error": f"{type(error).__name__}: {error}"[:300]})
                continue
            for result in batch:
                results.append(result)
                if "row" in result:
                    rows.write(json.dumps(result["row"], ensure_ascii=False) + "\n")
                if "pair" in result:
                    pairs.write(json.dumps(result["pair"], ensure_ascii=False) + "\n")
            rows.flush()
            pairs.flush()
            if done % 50 == 0:
                first = _stats(results)["first/all"]
                sys.stdout.write(f"{done}/{len(states)} states, {len(failed)} failed: {json.dumps(first)}\n")
                sys.stdout.flush()
    report = {"settings": settings, "failed_states": len(failed), **_stats(results), "failures": failed[:20]}
    (args.out / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

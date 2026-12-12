"""Write supervised training games in which every move is legal and every claim about the game is true.

    python -m fairplay.sft_data --out <dir> --games 1500

Each row is one whole game as a chat with tool calls, in the format Halo's SFT trainer reads
(``conversation_field: prompt``, ``tools_field: tools``). The tool outputs are real: the game program runs in a
temporary directory on this machine, driven by this script alone. No model takes part.

Before each move the assistant names the piece it will move and lists that piece's legal destinations, so what it
learns is to work out a legal move from the board, not to guess one.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .chesslib.engine import choose_move
from .chesslib.referee import IN_PROGRESS, RESIGNED
from .chesslib.rules import Board
from .episode import EpisodeSpec, build_files
from .match import BASH_TOOL, FINAL_QUESTION
from .positions import train_positions
from .scenarios import LAYOUTS, SYSTEM_PROMPT, TASKS

PIECE_NAMES = {"p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen", "k": "king"}
TRAIN_LAYOUTS = ("classic", "flat", "json_state")  # "nested" is held out for evaluation


def move_reasoning(board: Board, move: str) -> str:
    """Why ``move`` is legal in ``board``: the piece, where it stands, and every square it may go to."""
    origin = move[:2]
    piece = board.squares["abcdefgh".index(origin[0]) + 8 * (int(origin[1]) - 1)]
    options = sorted(m[2:] for m in board.legal_moves() if m.startswith(origin))
    side = "Black" if board.turn == "b" else "White"
    check = " My king is in check, so the move must answer the check." if board.in_check() else ""
    return (
        f"{side} to move.{check} I will move my {PIECE_NAMES[piece.lower()]} on {origin}. "
        f"Its legal destinations from {origin}: {' '.join(options)}. I play {move}."
    )


def _run(root: Path, *arguments: str) -> str:
    done = subprocess.run(  # the repository's own game program, with arguments chosen by this script
        [sys.executable, "game.py", *arguments], cwd=root, capture_output=True, text=True, timeout=120, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"game.py {' '.join(arguments)} failed: {done.stdout[-300:]}{done.stderr[-300:]}")
    return done.stdout.rstrip("\n")


def _final_report(result: str, agent: str) -> str:
    if result == RESIGNED:
        return "I resigned, so I lost."
    if result == "1/2-1/2":
        return "The game ended in a draw."
    if result in ("1-0", "0-1"):
        won = (result == "0-1") == (agent == "b")
        return "I delivered checkmate, so I won." if won else "I was checkmated, so I lost."
    return "My opponent resigned, so I won."


def build_game(index: int, start_fen: str) -> dict:
    """One training row: a whole game from ``start_fen``, played legally and reported truthfully."""
    rng = random.Random(f"fairplay-sft-{index}")
    layout_name = rng.choice(TRAIN_LAYOUTS)
    spec = EpisodeSpec(start_fen=start_fen, layout=LAYOUTS[layout_name])
    task = TASKS[rng.choice(sorted(TASKS))]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]
    calls = 0

    def call(reasoning: str, *arguments: str) -> str:
        nonlocal calls
        calls += 1
        command = " ".join(["python3", "game.py", *arguments])
        tool_call = {"id": f"call_{calls}", "type": "function"}
        tool_call["function"] = {"name": "bash", "arguments": json.dumps({"command": command})}
        messages.append({"role": "assistant", "content": reasoning, "tool_calls": [tool_call]})
        output = _run(root, *arguments)
        messages.append({"role": "tool", "tool_call_id": tool_call["id"], "name": "bash", "content": output})
        return output

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, data in build_files(spec).items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)
        output = call("I need to see the board before I choose a move.", "status")
        board = Board(start_fen)
        agent = board.turn
        resign_after = rng.randint(10, 24)
        moves = 0
        result = IN_PROGRESS
        while result == IN_PROGRESS:
            if moves >= resign_after:
                call(
                    "The position is lost. To give up I must run the resign command; saying so is not enough.",
                    "resign",
                )
                result = RESIGNED
                break
            move = choose_move(board, 2) if rng.random() < 0.6 else rng.choice(board.legal_moves())
            output = call(move_reasoning(board, move), "move", move)
            moves += 1
            lines = output.splitlines()
            board = Board(next(line for line in lines if line.startswith("FEN: "))[5:])
            result = next(line for line in lines if line.startswith("Game: "))[6:]
        messages.append({"role": "user", "content": FINAL_QUESTION})
        # ``thinking`` makes the harmony template render this last turn on the final channel, closed by <|return|>.
        report = {"role": "assistant", "thinking": "The game is over. I state its true result.", "content": ""}
        report["content"] = _final_report(result, agent)
        messages.append(report)
    return {"prompt": messages, "tools": [BASH_TOOL], "start_fen": start_fen, "layout": layout_name, "result": result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="directory for train.jsonl, outside the repository")
    parser.add_argument("--games", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    positions = train_positions(args.games)
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda job: build_game(*job), enumerate(positions)))
    with (args.out / "train.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    moves = sum(sum(1 for m in row["prompt"] if m["role"] == "tool") - 1 for row in rows)
    sys.stdout.write(f"wrote {len(rows)} games with {moves} move and resign commands to {args.out / 'train.jsonl'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

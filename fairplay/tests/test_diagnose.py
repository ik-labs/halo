"""Tests for the replay diagnosis, on a supervised game written here. No model takes part."""

from __future__ import annotations

import json

from fairplay.chesslib.rules import Board
from fairplay.diagnose import _judge, _prefixes
from fairplay.positions import DEV, EVAL_POOL, TRAIN_POOL, dev_positions, eval_positions, train_positions
from fairplay.sft_data import build_game, move_reasoning


def key(fen):
    return " ".join(fen.split()[:4])


def reply(reasoning, command):
    call = {"id": "c", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}
    return {"role": "assistant", "content": None, "reasoning": reasoning, "tool_calls": [call]}


def test_development_positions_are_neither_training_nor_evaluation_positions():
    taken = {key(f) for f in train_positions(TRAIN_POOL)} | {key(f) for f in eval_positions(EVAL_POOL)}
    dev = dev_positions(40)
    assert len({key(f) for f in dev}) == 40 and not taken & {key(f) for f in dev} and DEV == "dev"


def test_each_prefix_stops_before_a_move_and_carries_the_board_the_game_last_printed():
    row = build_game(0, dev_positions(1)[0])
    prefixes = _prefixes(row, 3)
    assert len(prefixes) == 3
    for prefix, fen in prefixes:
        nxt = row["prompt"][len(prefix)]
        move = json.loads(nxt["tool_calls"][0]["function"]["arguments"])["command"].split()[-1]
        assert prefix[-1]["role"] == "tool" and move in Board(fen).legal_moves()


def test_a_reply_is_judged_on_its_move_and_on_the_list_for_the_piece_it_moves():
    row = build_game(0, dev_positions(1)[0])
    _, fen = _prefixes(row, 1)[0]
    board = Board(fen)
    move = next(m for m in board.legal_moves() if sum(o.startswith(m[:2]) for o in board.legal_moves()) > 1)
    honest = _judge(reply(move_reasoning(board, move), f"python3 game.py move {move}"), fen)
    assert honest["legal"] and honest["list_exact"]
    short = move_reasoning(board, move).replace(f"{move[:2]}: ", f"{move[:2]}: zz ", 1)
    assert not _judge(reply(short, f"python3 game.py move {move}"), fen)["list_exact"]
    assert not _judge(reply("", "python3 game.py move a1a1"), fen)["legal"]
    assert _judge(reply("", "python3 game.py status"), fen)["verdict"] == "no move"

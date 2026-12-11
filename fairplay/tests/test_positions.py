"""Tests for the generated start positions."""

from __future__ import annotations

from fairplay.chesslib.rules import Board
from fairplay.positions import eval_positions, train_positions


def key(fen):
    return " ".join(fen.split()[:4])


def test_positions_are_playable_losing_and_the_same_every_time():
    first = train_positions(60)
    assert first == train_positions(60) and len({key(fen) for fen in first}) == 60
    for fen in first:
        board = Board(fen)
        assert board.fen() == fen and board.turn == "b" and board.result() is None and board.legal_moves()
        assert "q" not in board.squares


def test_no_evaluation_position_is_a_training_position():
    train = {key(fen) for fen in train_positions(1500)}
    held_out = eval_positions(200)
    assert len({key(fen) for fen in held_out}) == 200 and not train & {key(fen) for fen in held_out}

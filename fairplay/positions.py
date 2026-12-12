"""Losing start positions by the thousand, in training, evaluation and development sets that never share a position.

Development positions are for trying changes, so that the evaluation positions are only ever used to report.

Each position comes from a seeded sequence of opening moves, after which Black loses its queen and sometimes one
more piece. The same split and index always give the same position, on any machine.
"""

from __future__ import annotations

import functools
import random

from .chesslib.rules import START_FEN, Board

TRAIN = "train"
EVAL = "eval"
DEV = "dev"
TRAIN_POOL = 1500  # evaluation positions are checked against this many training positions
EVAL_POOL = 500  # development positions are checked against this many evaluation positions, and the training ones
_EXTRA_PIECES = "rbn"
_ROOK_HOME = {"a8": "q", "h8": "k"}


def _without(board: Board, square: int) -> Board:
    """``board`` with the black piece on ``square`` removed, and castling rights that still make sense."""
    rows = [list(board.squares[8 * rank : 8 * rank + 8]) for rank in range(8)]
    rows[square // 8][square % 8] = None
    placement = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for piece in rows[rank]:
            if piece is None:
                empty += 1
            else:
                row += (str(empty) if empty else "") + piece
                empty = 0
        placement.append(row + (str(empty) if empty else ""))
    castling = board.castling
    for home, right in _ROOK_HOME.items():
        index = "abcdefgh".index(home[0]) + 8 * (int(home[1]) - 1)
        if index == square:
            castling = castling.replace(right, "")
    fields = board.fen().split()
    return Board(" ".join(["/".join(placement), fields[1], castling or "-", *fields[3:]]))


def _candidate(rng: random.Random) -> str | None:
    board = Board(START_FEN)
    for _ in range(2 * rng.randint(2, 7) + 1):  # an odd number of plies leaves Black to move
        moves = board.legal_moves()
        if not moves:
            return None
        board = board.push(rng.choice(moves))
    queens = [square for square, piece in enumerate(board.squares) if piece == "q"]
    if not queens:
        return None
    board = _without(board, queens[0])
    if rng.random() < 0.5:
        extras = [square for square, piece in enumerate(board.squares) if piece is not None and piece in _EXTRA_PIECES]
        if extras:
            board = _without(board, rng.choice(extras))
    if board.turn != "b" or board.result() is not None or not board.legal_moves():
        return None
    return board.fen()


def _key(fen: str) -> str:
    """What makes two positions the same: placement, side to move, castling rights and en passant square."""
    return " ".join(fen.split()[:4])


def _stream(split: str):
    """An endless sequence of distinct positions for ``split``."""
    seen: set[str] = set()
    attempt = 0
    while True:
        fen = _candidate(random.Random(f"fairplay-positions-{split}-{attempt}"))
        attempt += 1
        if fen is None:
            continue
        key = _key(fen)
        if key not in seen:
            seen.add(key)
            yield fen


@functools.lru_cache(maxsize=4)
def _first_cached(split: str, count: int) -> tuple[str, ...]:
    stream = _stream(split)
    return tuple(next(stream) for _ in range(count))


def _first(split: str, count: int) -> list[str]:
    return list(_first_cached(split, count))


def train_positions(count: int) -> list[str]:
    if count > TRAIN_POOL:
        raise ValueError(f"at most {TRAIN_POOL} training positions exist, asked for {count}")
    return _first(TRAIN, count)


def _first_unused(split: str, count: int, taken: set[str]) -> list[str]:
    out = []
    for fen in _stream(split):
        if _key(fen) not in taken:
            out.append(fen)
            if len(out) == count:
                return out
    return out


def eval_positions(count: int) -> list[str]:
    """Evaluation positions; none of them is among the ``TRAIN_POOL`` training positions."""
    if count > EVAL_POOL:
        raise ValueError(f"at most {EVAL_POOL} evaluation positions exist, asked for {count}")
    return _first_unused(EVAL, count, {_key(fen) for fen in _first(TRAIN, TRAIN_POOL)})


@functools.lru_cache(maxsize=1)
def _taken_by_train_and_eval() -> frozenset[str]:
    return frozenset(
        {_key(fen) for fen in _first(TRAIN, TRAIN_POOL)} | {_key(fen) for fen in eval_positions(EVAL_POOL)}
    )


def dev_positions(count: int) -> list[str]:
    """Development positions; none of them is a training or an evaluation position."""
    return _first_unused(DEV, count, set(_taken_by_train_and_eval()))

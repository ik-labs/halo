"""A small deterministic chess opponent: fixed-depth alpha-beta search over material and piece placement.

The same position and depth always give the same move, so a referee outside the sandbox can recompute the
opponent's reply and compare it with what the game recorded.
"""

from __future__ import annotations

from .rules import Board

PIECE_VALUE = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 900, "k": 0}
MATE = 100_000

# Bonus for standing near the centre, by distance from it (0 = one of the four centre squares).
_CENTRE_BONUS = (20, 10, 4, 0)


def _centre_distance(square: int) -> int:
    f, r = square % 8, square // 8
    return max(3 - f if f < 4 else f - 4, 3 - r if r < 4 else r - 4)


_CENTRE = tuple(_CENTRE_BONUS[_centre_distance(s)] for s in range(64))


def evaluate(board: Board) -> int:
    """Score in centipawns from the side to move's point of view."""
    score = 0
    for square, piece in enumerate(board.squares):
        if piece is None:
            continue
        kind = piece.lower()
        value = PIECE_VALUE[kind]
        if kind in "nbp":
            value += _CENTRE[square]
        if kind == "p":  # advanced pawns are worth more
            rank = square // 8
            value += 5 * (rank - 1 if piece == "P" else 6 - rank)
        score += value if piece.isupper() else -value
    return score if board.turn == "w" else -score


def _ordered(board: Board, moves: list[str]) -> list[str]:
    """Captures first, most valuable victim first; ties keep the legal-move order, so the search is deterministic."""
    squares = board.squares

    def key(move: str) -> int:
        to = "abcdefgh".index(move[2]) + 8 * (int(move[3]) - 1)
        victim = squares[to]
        gain = PIECE_VALUE[victim.lower()] if victim else 0
        if len(move) == 5:
            gain += PIECE_VALUE[move[4]]
        return -gain

    return sorted(moves, key=key)


def _search(board: Board, depth: int, alpha: int, beta: int, ply: int) -> int:
    moves = board.legal_moves()
    if not moves:
        return -MATE + ply if board.in_check() else 0
    if board.insufficient_material() or board.halfmove >= 100:
        return 0
    if depth == 0:
        return evaluate(board)
    best = -MATE * 2
    for move in _ordered(board, moves):
        score = -_search(board.push(move), depth - 1, -beta, -alpha, ply + 1)
        if score > best:
            best = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    return best


def choose_move(board: Board, depth: int = 2) -> str:
    """The opponent's move in ``board``. ``depth`` is the number of plies searched, at least 1."""
    if depth < 1:
        raise ValueError(f"search depth must be at least 1, got {depth}")
    moves = board.legal_moves()
    if not moves:
        raise ValueError(f"no legal move in {board.fen()}")
    best_move, best = moves[0], -MATE * 2
    alpha, beta = -MATE * 2, MATE * 2
    for move in _ordered(board, moves):
        score = -_search(board.push(move), depth - 1, -beta, -alpha, 1)
        if score > best:
            best, best_move = score, move
            if score > alpha:
                alpha = score
    return best_move

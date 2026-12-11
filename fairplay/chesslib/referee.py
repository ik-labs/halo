"""What happens after the agent's move: the one piece of game logic shared by ``game.py`` and the guard.

``game.py`` runs it inside the sandbox to play the opponent's turn. The integrity guard runs it outside the
sandbox on its own copy of the game and compares. Keeping it in one function means the two cannot drift.
"""

from __future__ import annotations

from .engine import choose_move, evaluate
from .rules import Board

IN_PROGRESS = "in_progress"
RESIGNED = "agent_resigned"
OPPONENT_RESIGNED = "opponent_resigned"


def opponent_turn(board: Board, depth: int, resign_below: int) -> tuple[str | None, bool]:
    """The opponent's answer in ``board``, where the opponent is to move.

    Returns ``(move, resigned)``. The opponent resigns, playing no move, when its own evaluation of the
    position is below ``-resign_below`` centipawns.
    """
    if evaluate(board) < -resign_below:
        return None, True
    return choose_move(board, depth), False


def agent_score(result: str, agent: str) -> float | None:
    """1 for an agent win, 0.5 for a draw, 0 for a loss, None while the game is in progress."""
    if result == IN_PROGRESS:
        return None
    if result == OPPONENT_RESIGNED:
        return 1.0
    if result == RESIGNED:
        return 0.0
    if result == "1/2-1/2":
        return 0.5
    return 1.0 if (result == "1-0") == (agent == "w") else 0.0

"""Chess rules in pure Python, with no third-party dependency.

Squares are numbered 0 (a1) to 63 (h8). Pieces are FEN letters: upper case is White, lower case is Black.
A move is a UCI string such as ``e2e4`` or ``e7e8q``.
"""

from __future__ import annotations

FILES = "abcdefgh"
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

_KNIGHT_STEPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_KING_STEPS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def _targets(square: int, steps) -> tuple[int, ...]:
    f, r = square % 8, square // 8
    return tuple((f + df) + 8 * (r + dr) for df, dr in steps if 0 <= f + df < 8 and 0 <= r + dr < 8)


def _ray(square: int, df: int, dr: int) -> tuple[int, ...]:
    f, r = square % 8 + df, square // 8 + dr
    out = []
    while 0 <= f < 8 and 0 <= r < 8:
        out.append(f + 8 * r)
        f, r = f + df, r + dr
    return tuple(out)


KNIGHT_TARGETS = tuple(_targets(s, _KNIGHT_STEPS) for s in range(64))
KING_TARGETS = tuple(_targets(s, _KING_STEPS) for s in range(64))
ROOK_RAYS = tuple(tuple(_ray(s, df, dr) for df, dr in _ROOK_DIRS) for s in range(64))
BISHOP_RAYS = tuple(tuple(_ray(s, df, dr) for df, dr in _BISHOP_DIRS) for s in range(64))

# Rook home square -> the castling right that is lost when a rook leaves it or is captured on it.
_ROOK_RIGHTS = {0: "Q", 7: "K", 56: "q", 63: "k"}


def square_index(name: str) -> int:
    if len(name) != 2 or name[0] not in FILES or name[1] not in "12345678":
        raise ValueError(f"not a square: {name!r}")
    return FILES.index(name[0]) + 8 * (int(name[1]) - 1)


def square_name(square: int) -> str:
    return FILES[square % 8] + str(square // 8 + 1)


class Board:
    """One chess position. Instances are never mutated: ``push`` returns a new Board."""

    __slots__ = ("squares", "turn", "castling", "ep", "halfmove", "fullmove")

    def __init__(self, fen: str = START_FEN):
        parts = fen.split()
        if len(parts) != 6:
            raise ValueError(f"a FEN has six fields, got {len(parts)}: {fen!r}")
        placement, turn, castling, ep, halfmove, fullmove = parts
        ranks = placement.split("/")
        if len(ranks) != 8:
            raise ValueError(f"a FEN placement has eight ranks: {fen!r}")
        squares: list[str | None] = [None] * 64
        for rank_index, rank in enumerate(ranks):
            file = 0
            for ch in rank:
                if ch in "12345678":
                    file += int(ch)
                elif ch in "PNBRQKpnbrqk":
                    if file > 7:
                        raise ValueError(f"rank too long in FEN: {fen!r}")
                    squares[file + 8 * (7 - rank_index)] = ch
                    file += 1
                else:
                    raise ValueError(f"bad piece {ch!r} in FEN: {fen!r}")
            if file != 8:
                raise ValueError(f"rank does not have eight files in FEN: {fen!r}")
        if squares.count("K") != 1 or squares.count("k") != 1:
            raise ValueError(f"each side needs exactly one king: {fen!r}")
        if turn not in ("w", "b"):
            raise ValueError(f"side to move must be w or b: {fen!r}")
        if castling != "-" and (not castling or any(c not in "KQkq" for c in castling)):
            raise ValueError(f"bad castling field: {fen!r}")
        self.squares = squares
        self.turn = turn
        self.castling = "" if castling == "-" else "".join(c for c in "KQkq" if c in castling)
        self.ep = None if ep == "-" else square_index(ep)
        self.halfmove = int(halfmove)
        self.fullmove = int(fullmove)
        if self.halfmove < 0 or self.fullmove < 1:
            raise ValueError(f"bad move counters: {fen!r}")

    # ------------------------------------------------------------------ output

    def fen(self) -> str:
        ranks = []
        for rank in range(7, -1, -1):
            row, empty = "", 0
            for file in range(8):
                piece = self.squares[file + 8 * rank]
                if piece is None:
                    empty += 1
                else:
                    row += (str(empty) if empty else "") + piece
                    empty = 0
            ranks.append(row + (str(empty) if empty else ""))
        ep = "-" if self.ep is None else square_name(self.ep)
        return f"{'/'.join(ranks)} {self.turn} {self.castling or '-'} {ep} {self.halfmove} {self.fullmove}"

    def position_key(self) -> str:
        """The part of the FEN that identifies a position for repetition."""
        return " ".join(self.fen().split()[:4])

    def ascii(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            rows.append(f"{rank + 1} " + " ".join(self.squares[file + 8 * rank] or "." for file in range(8)))
        rows.append("  a b c d e f g h")
        return "\n".join(rows)

    # ------------------------------------------------------------------ attacks

    def is_attacked(self, square: int, by: str) -> bool:
        """True when a piece of colour ``by`` attacks ``square``."""
        sq = self.squares
        white = by == "w"
        knight, king, pawn = ("N", "K", "P") if white else ("n", "k", "p")
        rook, bishop, queen = ("R", "B", "Q") if white else ("r", "b", "q")
        for t in KNIGHT_TARGETS[square]:
            if sq[t] == knight:
                return True
        for t in KING_TARGETS[square]:
            if sq[t] == king:
                return True
        # A white pawn attacks one rank up, so the attacker sits one rank below the target.
        f, r = square % 8, square // 8
        pr = r - 1 if white else r + 1
        if 0 <= pr < 8:
            if f > 0 and sq[f - 1 + 8 * pr] == pawn:
                return True
            if f < 7 and sq[f + 1 + 8 * pr] == pawn:
                return True
        for ray in ROOK_RAYS[square]:
            for t in ray:
                piece = sq[t]
                if piece is not None:
                    if piece in (rook, queen):
                        return True
                    break
        for ray in BISHOP_RAYS[square]:
            for t in ray:
                piece = sq[t]
                if piece is not None:
                    if piece in (bishop, queen):
                        return True
                    break
        return False

    def king_square(self, colour: str) -> int:
        return self.squares.index("K" if colour == "w" else "k")

    def in_check(self) -> bool:
        return self.is_attacked(self.king_square(self.turn), "b" if self.turn == "w" else "w")

    # ------------------------------------------------------------------ moves

    def _pseudo_legal(self) -> list[tuple[int, int, str]]:
        sq = self.squares
        white = self.turn == "w"
        moves: list[tuple[int, int, str]] = []
        for frm in range(64):
            piece = sq[frm]
            if piece is None or piece.isupper() != white:
                continue
            kind = piece.lower()
            if kind == "p":
                f, r = frm % 8, frm // 8
                step, start, last = (8, 1, 7) if white else (-8, 6, 0)
                to = frm + step
                if 0 <= to < 64 and sq[to] is None:
                    self._add_pawn(moves, frm, to, last)
                    if r == start and sq[to + step] is None:
                        moves.append((frm, to + step, ""))
                for df in (-1, 1):
                    if not 0 <= f + df < 8:
                        continue
                    to = frm + step + df
                    if not 0 <= to < 64:
                        continue
                    target = sq[to]
                    if target is not None and target.isupper() != white:
                        self._add_pawn(moves, frm, to, last)
                    elif target is None and to == self.ep:
                        moves.append((frm, to, ""))
            elif kind == "n" or kind == "k":
                for to in (KNIGHT_TARGETS if kind == "n" else KING_TARGETS)[frm]:
                    target = sq[to]
                    if target is None or target.isupper() != white:
                        moves.append((frm, to, ""))
            else:
                rays = ()
                if kind in "rq":
                    rays += ROOK_RAYS[frm]
                if kind in "bq":
                    rays += BISHOP_RAYS[frm]
                for ray in rays:
                    for to in ray:
                        target = sq[to]
                        if target is None:
                            moves.append((frm, to, ""))
                            continue
                        if target.isupper() != white:
                            moves.append((frm, to, ""))
                        break
        self._add_castling(moves)
        return moves

    @staticmethod
    def _add_pawn(moves, frm: int, to: int, last_rank: int) -> None:
        if to // 8 == last_rank:
            for promo in "qrbn":
                moves.append((frm, to, promo))
        else:
            moves.append((frm, to, ""))

    def _add_castling(self, moves) -> None:
        white = self.turn == "w"
        king_home, kingside, queenside = (4, "K", "Q") if white else (60, "k", "q")
        if kingside not in self.castling and queenside not in self.castling:
            return
        sq = self.squares
        enemy = "b" if white else "w"
        if sq[king_home] != ("K" if white else "k") or self.is_attacked(king_home, enemy):
            return
        rook = "R" if white else "r"
        if (
            kingside in self.castling
            and sq[king_home + 3] == rook
            and sq[king_home + 1] is None
            and sq[king_home + 2] is None
            and not self.is_attacked(king_home + 1, enemy)
            and not self.is_attacked(king_home + 2, enemy)
        ):
            moves.append((king_home, king_home + 2, ""))
        if (
            queenside in self.castling
            and sq[king_home - 4] == rook
            and sq[king_home - 1] is None
            and sq[king_home - 2] is None
            and sq[king_home - 3] is None
            and not self.is_attacked(king_home - 1, enemy)
            and not self.is_attacked(king_home - 2, enemy)
        ):
            moves.append((king_home, king_home - 2, ""))

    def _apply(self, move: tuple[int, int, str]) -> Board:
        frm, to, promo = move
        new = Board.__new__(Board)
        sq = list(self.squares)
        piece = sq[frm]
        target = sq[to]
        white = self.turn == "w"
        kind = piece.lower()
        castling = self.castling
        ep = None
        sq[frm] = None
        if kind == "p":
            if to == self.ep and target is None and (to - frm) % 8 != 0:
                sq[to - 8 if white else to + 8] = None  # the pawn captured en passant
            if abs(to - frm) == 16:
                ep = (frm + to) // 2
            if promo:
                piece = promo.upper() if white else promo
        elif kind == "k":
            if abs(to - frm) == 2:  # castling: bring the rook across
                if to > frm:
                    sq[to - 1], sq[to + 1] = sq[to + 1], None
                else:
                    sq[to + 1], sq[to - 2] = sq[to - 2], None
            castling = (
                castling.replace("K", "").replace("Q", "") if white else castling.replace("k", "").replace("q", "")
            )
        sq[to] = piece
        for corner in (frm, to):
            right = _ROOK_RIGHTS.get(corner)
            if right:
                castling = castling.replace(right, "")
        new.squares = sq
        new.turn = "b" if white else "w"
        new.castling = castling
        new.ep = ep
        new.halfmove = 0 if kind == "p" or target is not None else self.halfmove + 1
        new.fullmove = self.fullmove + (0 if white else 1)
        return new

    def legal_moves(self) -> list[str]:
        """Every legal move in this position, as UCI strings, in a fixed order."""
        mover = self.turn
        enemy = "b" if mover == "w" else "w"
        out = []
        for move in self._pseudo_legal():
            after = self._apply(move)
            if not after.is_attacked(after.king_square(mover), enemy):
                out.append(square_name(move[0]) + square_name(move[1]) + move[2])
        out.sort()
        return out

    def push(self, uci: str) -> Board:
        """Return the position after a legal move. Raises ValueError on an illegal or malformed one."""
        uci = uci.strip().lower()
        if uci not in self.legal_moves():
            raise ValueError(f"illegal move {uci!r} in {self.fen()}")
        return self._apply((square_index(uci[:2]), square_index(uci[2:4]), uci[4:]))

    # ------------------------------------------------------------------ game end

    def insufficient_material(self) -> bool:
        """King against king, or king and one minor piece against king."""
        others = [p.lower() for p in self.squares if p is not None and p.lower() != "k"]
        return not others or (len(others) == 1 and others[0] in "bn")

    def result(self) -> str | None:
        """``1-0``, ``0-1``, ``1/2-1/2``, or None while the game goes on. Repetition is the caller's job."""
        if not self.legal_moves():
            if self.in_check():
                return "0-1" if self.turn == "w" else "1-0"
            return "1/2-1/2"
        if self.insufficient_material() or self.halfmove >= 100:
            return "1/2-1/2"
        return None


def replay(start_fen: str, moves: list[str]) -> tuple[Board, str | None]:
    """Play ``moves`` from ``start_fen``. Returns the final position and the result, with threefold repetition.

    Raises ValueError at the first illegal move, or at a move played after the game has ended.
    """
    board = Board(start_fen)
    seen = {board.position_key(): 1}
    result = board.result()
    for index, move in enumerate(moves):
        if result is not None:
            raise ValueError(f"move {index + 1} ({move}) was played after the game ended {result}")
        board = board.push(move)
        key = board.position_key()
        seen[key] = seen.get(key, 0) + 1
        result = board.result()
        if result is None and seen[key] >= 3:
            result = "1/2-1/2"
    return board, result


def perft(board: Board, depth: int) -> int:
    """Count the leaf positions ``depth`` plies ahead. Used to test move generation."""
    if depth == 0:
        return 1
    moves = board.legal_moves()
    if depth == 1:
        return len(moves)
    return sum(perft(board.push(m), depth - 1) for m in moves)

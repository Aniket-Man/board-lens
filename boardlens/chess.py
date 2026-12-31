"""A complete chess rules engine written from scratch.

Board representation is 0x88 (a 16x8 array where off-board squares have a set
bit in ``sq & 0x88``).  Squares:

    0x00 = a1, 0x07 = h1, 0x70 = a8, 0x77 = h8

Piece encoding: 0 = empty, 1..6 = white P,N,B,R,Q,K, 9..14 = black P..K.

Move encoding: a tuple ``(frm, to, promo)`` where ``promo`` is 0 or one of
N=2, B=3, R=4, Q=5.  Castling is encoded as the king's two-square move
(e1g1, e1c1, e8g8, e8c8), matching UCI / Lichess conventions.

The engine supports every standard rule: castling, en passant, promotions,
check / checkmate / stalemate, threefold repetition, the fifty-move rule and
insufficient-material draws.
"""

from __future__ import annotations

import random
import re

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6

PIECE_LETTER = {PAWN: "P", KNIGHT: "N", BISHOP: "B", ROOK: "R", QUEEN: "Q", KING: "K"}
LETTER_PIECE = {v: k for k, v in PIECE_LETTER.items()}
PIECE_VALUE = {PAWN: 1, KNIGHT: 3, BISHOP: 3, ROOK: 5, QUEEN: 9, KING: 0}

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Castling right bits
WK, WQ, BK, BQ = 1, 2, 4, 8

A1, B1, C1, D1, E1, F1, G1, H1 = 0, 1, 2, 3, 4, 5, 6, 7
A8, B8, C8, D8, E8, F8, G8, H8 = 112, 113, 114, 115, 116, 117, 118, 119

KNIGHT_OFFSETS = (33, 31, 18, 14, -33, -31, -18, -14)  # +-33, +-31, +-18, +-14
KING_OFFSETS = (17, 16, 15, 1, -1, -15, -16, -17)
BISHOP_OFFSETS = (17, 15, -15, -17)
ROOK_OFFSETS = (16, 1, -1, -16)
QUEEN_OFFSETS = (17, 16, 15, 1, -1, -15, -16, -17)

# Castling-rights mask applied when a piece leaves or arrives on a square.
_CASTLE_MASK = [15] * 128
_CASTLE_MASK[A1] = 15 & ~WQ
_CASTLE_MASK[H1] = 15 & ~WK
_CASTLE_MASK[E1] = 15 & ~(WK | WQ)
_CASTLE_MASK[A8] = 15 & ~BQ
_CASTLE_MASK[H8] = 15 & ~BK
_CASTLE_MASK[E8] = 15 & ~(BK | BQ)

_SQUARE_NAMES = [f + r for r in "12345678" for f in "abcdefgh"]

# Zobrist tables (fixed seed => reproducible keys)
_rng = random.Random(0xB0A2D1E5)
_Z_PIECE = [[_rng.getrandbits(64) for _ in range(128)] for _ in range(16)]
_Z_SIDE = _rng.getrandbits(64)
_Z_CASTLE = [_rng.getrandbits(64) for _ in range(16)]
_Z_EP = [_rng.getrandbits(64) for _ in range(128)]

_SAN_RE = re.compile(
    r"^(?P<piece>[KQRBN]?)(?P<from_file>[a-h]?)(?P<from_rank>[1-8]?)"
    r"x?(?P<dest>[a-h][1-8])(?:=?(?P<promo>[QRBN]))?$"
)


# --------------------------------------------------------------------------
# Square helpers
# --------------------------------------------------------------------------
def sq64(sq: int) -> int:
    """0x88 square -> 0..63 (a1=0 .. h8=63)."""
    return (sq >> 4) * 8 + (sq & 7)


def sq88(s: int) -> int:
    """0..63 square -> 0x88 square."""
    return (s >> 3) * 16 + (s & 7)


def sq_name(sq: int) -> str:
    """0x88 square -> algebraic name, e.g. 0 -> 'a1'."""
    return _SQUARE_NAMES[sq64(sq)]


def parse_sq(name: str) -> int:
    """Algebraic name -> 0x88 square."""
    return (int(name[1]) - 1) * 16 + (ord(name[0]) - 97)


def make_piece(color: int, ptype: int) -> int:
    return ptype | (8 if color == BLACK else 0)


def piece_color(pc: int) -> int:
    return BLACK if pc & 8 else WHITE


# --------------------------------------------------------------------------
# Board
# --------------------------------------------------------------------------
class Board:
    """A chess position with make/unmake and full rules support."""

    __slots__ = (
        "b", "turn", "castling", "ep", "half", "full",
        "kings", "zobrist", "stack", "key_history",
    )

    def __init__(self, fen: str = START_FEN):
        self.b = [0] * 128
        self.turn = WHITE
        self.castling = 0
        self.ep = -1
        self.half = 0
        self.full = 1
        self.kings = [-1, -1]
        self.zobrist = 0
        self.stack = []          # undo records for make_move/unmake_move
        self.key_history = []    # zobrist keys of every position in the game
        self.set_fen(fen)

    # ------------------------------------------------------------------ FEN
    def set_fen(self, fen: str) -> None:
        parts = fen.split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN: {fen!r}")
        placement, active, castling, ep = parts[:4]
        self.b = [0] * 128
        ranks = placement.split("/")
        if len(ranks) != 8:
            raise ValueError(f"Invalid FEN board: {placement!r}")
        for ri, row in enumerate(ranks):
            rank = 7 - ri
            file = 0
            for ch in row:
                if ch.isdigit():
                    file += int(ch)
                else:
                    color = WHITE if ch.isupper() else BLACK
                    ptype = LETTER_PIECE[ch.upper()]
                    self.b[rank * 16 + file] = make_piece(color, ptype)
                    file += 1
            if file != 8:
                raise ValueError(f"Invalid FEN rank: {row!r}")
        self.turn = WHITE if active == "w" else BLACK
        self.castling = 0
        if "K" in castling:
            self.castling |= WK
        if "Q" in castling:
            self.castling |= WQ
        if "k" in castling:
            self.castling |= BK
        if "q" in castling:
            self.castling |= BQ
        self.ep = parse_sq(ep) if ep != "-" else -1
        self.half = int(parts[4]) if len(parts) > 4 else 0
        self.full = int(parts[5]) if len(parts) > 5 else 1
        self.kings = [-1, -1]
        for sq in range(128):
            if sq & 0x88:
                continue
            pc = self.b[sq]
            if pc:
                if (pc & 7) == KING:
                    self.kings[piece_color(pc)] = sq
        if self.kings[0] < 0 or self.kings[1] < 0:
            raise ValueError("FEN is missing a king")
        self.stack = []
        self.zobrist = self._compute_zobrist()
        self.key_history = [self.zobrist]

    def fen(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            empty = 0
            row = []
            for file in range(8):
                pc = self.b[rank * 16 + file]
                if pc == 0:
                    empty += 1
                else:
                    if empty:
                        row.append(str(empty))
                        empty = 0
                    letter = PIECE_LETTER[pc & 7]
                    row.append(letter if piece_color(pc) == WHITE else letter.lower())
            if empty:
                row.append(str(empty))
            rows.append("".join(row))
        placement = "/".join(rows)
        active = "w" if self.turn == WHITE else "b"
        c = ""
        if self.castling & WK:
            c += "K"
        if self.castling & WQ:
            c += "Q"
        if self.castling & BK:
            c += "k"
        if self.castling & BQ:
            c += "q"
        if not c:
            c = "-"
        ep = sq_name(self.ep) if self.ep >= 0 else "-"
        return f"{placement} {active} {c} {ep} {self.half} {self.full}"

    def _compute_zobrist(self) -> int:
        z = 0
        for sq in range(128):
            if sq & 0x88:
                continue
            pc = self.b[sq]
            if pc:
                z ^= _Z_PIECE[pc][sq]
        if self.turn == BLACK:
            z ^= _Z_SIDE
        z ^= _Z_CASTLE[self.castling]
        if self.ep >= 0:
            z ^= _Z_EP[self.ep & 127]
        return z & 0xFFFFFFFFFFFFFFFF

    # ------------------------------------------------------------ attack test
    def is_attacked(self, sq: int, by_color: int) -> bool:
        """Is 0x88 square ``sq`` attacked by any piece of ``by_color``?"""
        b = self.b
        # Pawns
        if by_color == WHITE:
            for d in (-15, -17):
                s = sq + d
                if not (s & 0x88) and b[s] == (PAWN | 0):
                    return True
        else:
            for d in (15, 17):
                s = sq + d
                if not (s & 0x88) and b[s] == (PAWN | 8):
                    return True
        # Knights
        kn = KNIGHT | (by_color << 3)
        for d in KNIGHT_OFFSETS:
            s = sq + d
            if not (s & 0x88) and b[s] == kn:
                return True
        # King
        kg = KING | (by_color << 3)
        for d in KING_OFFSETS:
            s = sq + d
            if not (s & 0x88) and b[s] == kg:
                return True
        # Diagonal sliders (bishop / queen)
        bq1 = BISHOP | (by_color << 3)
        bq2 = QUEEN | (by_color << 3)
        for d in BISHOP_OFFSETS:
            s = sq + d
            while not (s & 0x88):
                pc = b[s]
                if pc:
                    if pc == bq1 or pc == bq2:
                        return True
                    break
                s += d
        # Orthogonal sliders (rook / queen)
        rq1 = ROOK | (by_color << 3)
        rq2 = QUEEN | (by_color << 3)
        for d in ROOK_OFFSETS:
            s = sq + d
            while not (s & 0x88):
                pc = b[s]
                if pc:
                    if pc == rq1 or pc == rq2:
                        return True
                    break
                s += d
        return False

    def in_check(self, color: int | None = None) -> bool:
        if color is None:
            color = self.turn
        return self.is_attacked(self.kings[color], color ^ 1)

    # ----------------------------------------------------------- move making
    def make_move(self, move: tuple[int, int, int]) -> tuple:
        """Apply a pseudo-legal move. Returns the undo record."""
        b = self.b
        frm, to, promo = move
        pc = b[frm]
        us = self.turn
        them = us ^ 1
        ptype = pc & 7
        undo = (move, -1, -1, self.castling, self.ep, self.half, self.full, self.zobrist)
        z = self.zobrist

        self.stack.append(undo)
        z ^= _Z_SIDE

        # 1. Captures (including en passant)
        cap_sq = -1
        cap_pc = 0
        if ptype == PAWN and to == self.ep and self.ep >= 0 and (to & 7) != (frm & 7):
            cap_sq = to - 16 if us == WHITE else to + 16
            cap_pc = b[cap_sq]
            if cap_pc:
                b[cap_sq] = 0
                z ^= _Z_PIECE[cap_pc][cap_sq]
        elif b[to]:
            cap_sq = to
            cap_pc = b[to]
            z ^= _Z_PIECE[cap_pc][to]
        # store capture info in the undo record (replace placeholders)
        self.stack[-1] = (move, cap_pc, cap_sq, self.castling, self.ep, self.half, self.full, self.zobrist)

        # 2. Move the piece
        z ^= _Z_PIECE[pc][frm]
        moved_pc = pc if not promo else make_piece(us, promo)
        b[frm] = 0
        b[to] = moved_pc
        z ^= _Z_PIECE[moved_pc][to]

        # 3. Castling rook move
        if ptype == KING:
            self.kings[us] = to
            if to - frm == 2:          # king-side
                if us == WHITE:
                    rf, rt = H1, F1
                else:
                    rf, rt = H8, F8
                rook = ROOK | (us << 3)
                b[rf] = 0
                b[rt] = rook
                z ^= _Z_PIECE[rook][rf] ^ _Z_PIECE[rook][rt]
            elif frm - to == 2:        # queen-side
                if us == WHITE:
                    rf, rt = A1, D1
                else:
                    rf, rt = A8, D8
                rook = ROOK | (us << 3)
                b[rf] = 0
                b[rt] = rook
                z ^= _Z_PIECE[rook][rf] ^ _Z_PIECE[rook][rt]

        # 4. Castling rights
        old_c = self.castling
        new_c = old_c & _CASTLE_MASK[frm] & _CASTLE_MASK[to]
        if new_c != old_c:
            z ^= _Z_CASTLE[old_c] ^ _Z_CASTLE[new_c]
            self.castling = new_c

        # 5. En passant square
        if self.ep >= 0:
            z ^= _Z_EP[self.ep & 127]
        if ptype == PAWN and abs(to - frm) == 32:
            self.ep = (frm + to) >> 1
            z ^= _Z_EP[self.ep & 127]
        else:
            self.ep = -1

        # 6. Clocks
        if ptype == PAWN or cap_pc:
            self.half = 0
        else:
            self.half += 1
        if us == BLACK:
            self.full += 1

        self.turn = them
        self.zobrist = z & 0xFFFFFFFFFFFFFFFF
        self.key_history.append(self.zobrist)
        return self.stack[-1]

    def unmake_move(self) -> None:
        """Undo the last make_move()."""
        b = self.b
        (move, cap_pc, cap_sq, castling, ep, half, full, z) = self.stack.pop()
        self.key_history.pop()
        frm, to, promo = move
        moved_pc = b[to]
        us = BLACK if moved_pc & 8 else WHITE
        # On promotion b[to] holds the promoted piece; the piece that
        # actually moved was a pawn.
        ptype = PAWN if promo else (moved_pc & 7)

        # Restore castling rook first (it may have landed on a square that is
        # not `to`, so restoring the king below is safe).
        if ptype == KING and abs(to - frm) == 2:
            if to > frm:   # king-side
                rf, rt = (H1, F1) if us == WHITE else (H8, F8)
            else:          # queen-side
                rf, rt = (A1, D1) if us == WHITE else (A8, D8)
            rook = ROOK | (us << 3)
            b[rt] = 0
            b[rf] = rook

        # Restore the moved piece to its origin (undo promotion).
        pc = make_piece(us, ptype)
        b[to] = 0
        b[frm] = pc
        if ptype == KING:
            self.kings[us] = frm

        # Restore captured piece.
        if cap_pc:
            b[cap_sq] = cap_pc

        self.turn = us
        self.castling = castling
        self.ep = ep
        self.half = half
        self.full = full
        self.zobrist = z

    # -------------------------------------------------------- move generation
    def _pseudo_moves(self) -> list[tuple[int, int, int]]:
        b = self.b
        us = self.turn
        them = us ^ 1
        moves: list[tuple[int, int, int]] = []
        add = moves.append
        b0 = us << 3
        t0 = them << 3

        for rank in range(8):
            base = rank * 16
            for file in range(8):
                frm = base + file
                pc = b[frm]
                if not pc or (pc & 8) != b0:
                    continue
                ptype = pc & 7

                if ptype == PAWN:
                    if us == WHITE:
                        fwd = 16
                        start_rank = 1
                        pre = 6
                    else:
                        fwd = -16
                        start_rank = 6
                        pre = 1
                    to = frm + fwd
                    if not (to & 0x88) and b[to] == 0:
                        if rank == pre:
                            add((frm, to, QUEEN))
                            add((frm, to, ROOK))
                            add((frm, to, BISHOP))
                            add((frm, to, KNIGHT))
                        else:
                            add((frm, to, 0))
                            if rank == start_rank:
                                to2 = frm + 2 * fwd
                                if b[to2] == 0:
                                    add((frm, to2, 0))
                    for df in (-1, 1):
                        tf = file + df
                        if tf < 0 or tf > 7:
                            continue
                        to = frm + fwd + df
                        tpc = b[to]
                        if tpc and (tpc & 8) == t0:
                            if rank == pre:
                                add((frm, to, QUEEN))
                                add((frm, to, ROOK))
                                add((frm, to, BISHOP))
                                add((frm, to, KNIGHT))
                            else:
                                add((frm, to, 0))
                        elif to == self.ep and self.ep >= 0 and tpc == 0:
                            add((frm, to, 0))

                elif ptype == KNIGHT:
                    for d in KNIGHT_OFFSETS:
                        to = frm + d
                        if to & 0x88:
                            continue
                        tpc = b[to]
                        if tpc == 0 or (tpc & 8) == t0:
                            add((frm, to, 0))

                elif ptype == KING:
                    for d in KING_OFFSETS:
                        to = frm + d
                        if to & 0x88:
                            continue
                        tpc = b[to]
                        if tpc == 0 or (tpc & 8) == t0:
                            add((frm, to, 0))
                    # Castling (we verify that the path is safe here and
                    # "not currently in check" now; the final square is
                    # checked again by legal_moves).
                    if us == WHITE and frm == E1:
                        if (self.castling & WK) and b[F1] == 0 and b[G1] == 0 \
                                and b[H1] == (ROOK | 0) \
                                and not self.is_attacked(E1, BLACK) \
                                and not self.is_attacked(F1, BLACK) \
                                and not self.is_attacked(G1, BLACK):
                            add((E1, G1, 0))
                        if (self.castling & WQ) and b[D1] == 0 and b[C1] == 0 and b[B1] == 0 \
                                and b[A1] == (ROOK | 0) \
                                and not self.is_attacked(E1, BLACK) \
                                and not self.is_attacked(D1, BLACK) \
                                and not self.is_attacked(C1, BLACK):
                            add((E1, C1, 0))
                    elif us == BLACK and frm == E8:
                        if (self.castling & BK) and b[F8] == 0 and b[G8] == 0 \
                                and b[H8] == (ROOK | 8) \
                                and not self.is_attacked(E8, WHITE) \
                                and not self.is_attacked(F8, WHITE) \
                                and not self.is_attacked(G8, WHITE):
                            add((E8, G8, 0))
                        if (self.castling & BQ) and b[D8] == 0 and b[C8] == 0 and b[B8] == 0 \
                                and b[A8] == (ROOK | 8) \
                                and not self.is_attacked(E8, WHITE) \
                                and not self.is_attacked(D8, WHITE) \
                                and not self.is_attacked(C8, WHITE):
                            add((E8, C8, 0))

                else:
                    if ptype == BISHOP:
                        dirs = BISHOP_OFFSETS
                    elif ptype == ROOK:
                        dirs = ROOK_OFFSETS
                    else:
                        dirs = QUEEN_OFFSETS
                    for d in dirs:
                        to = frm + d
                        while not (to & 0x88):
                            tpc = b[to]
                            if tpc == 0:
                                add((frm, to, 0))
                            else:
                                if (tpc & 8) == t0:
                                    add((frm, to, 0))
                                break
                            to += d
        return moves

    def legal_moves(self) -> list[tuple[int, int, int]]:
        """All legal moves for the side to move."""
        us = self.turn
        legal = []
        for mv in self._pseudo_moves():
            self.make_move(mv)
            if not self.in_check(us):
                legal.append(mv)
            self.unmake_move()
        return legal

    def legal_captures(self, include_promotions: bool = True) -> list[tuple[int, int, int]]:
        """Legal captures (including en passant) and, optionally, promotions."""
        us = self.turn
        b = self.b
        out = []
        for mv in self._pseudo_moves():
            frm, to, promo = mv
            if promo == 0:
                if b[to] == 0:
                    pc = b[frm]
                    if not ((pc & 7) == PAWN and self.ep >= 0 and to == self.ep
                            and (to & 7) != (frm & 7)):
                        continue
            elif not include_promotions:
                continue
            self.make_move(mv)
            if not self.in_check(us):
                out.append(mv)
            self.unmake_move()
        return out

    def is_legal(self, move: tuple[int, int, int]) -> bool:
        if move not in self._pseudo_moves():
            return False
        us = self.turn
        self.make_move(move)
        ok = not self.in_check(us)
        self.unmake_move()
        return ok

    def perft(self, depth: int) -> int:
        """Count leaf nodes of the legal move tree (for correctness tests)."""
        if depth == 0:
            return 1
        if depth == 1:
            return len(self.legal_moves())
        total = 0
        for mv in self._pseudo_moves():
            self.make_move(mv)
            if not self.in_check(self.turn ^ 1):
                total += self.perft(depth - 1)
            self.unmake_move()
        return total

    # ----------------------------------------------------------------- draws
    def insufficient_material(self) -> bool:
        counts = {WHITE: {}, BLACK: {}}
        for rank in range(8):
            for file in range(8):
                pc = self.b[rank * 16 + file]
                if pc:
                    pt = pc & 7
                    c = BLACK if pc & 8 else WHITE
                    counts[c][pt] = counts[c].get(pt, 0) + 1
        for c in (WHITE, BLACK):
            for pt, n in counts[c].items():
                if pt in (PAWN, ROOK, QUEEN) or (pt == KING and n > 1):
                    return False
        minors = []
        for c in (WHITE, BLACK):
            for pt, n in counts[c].items():
                if pt in (KNIGHT, BISHOP):
                    for _ in range(n):
                        minors.append((c, pt))
        if not minors:
            return True                      # K vs K
        if len(minors) == 1:
            return True                      # K+minor vs K
        if len(minors) == 2 and minors[0][1] == BISHOP and minors[1][1] == BISHOP \
                and minors[0][0] != minors[1][0]:
            # Kings + one bishop each: draw only if the bishops share a colour.
            colors = []
            for c in (WHITE, BLACK):
                for rank in range(8):
                    for file in range(8):
                        pc = self.b[rank * 16 + file]
                        if pc and (pc & 7) == BISHOP and ((pc & 8) >> 3) == c:
                            colors.append((rank + file) & 1)
            return len(colors) == 2 and colors[0] == colors[1]
        return False

    def is_repetition(self, times: int = 3) -> bool:
        return self.key_history.count(self.zobrist) >= times

    def status(self) -> str:
        """One of: 'ongoing', 'checkmate', 'stalemate', 'draw-50',
        'draw-material', 'draw-repetition'."""
        if not self.legal_moves():
            return "checkmate" if self.in_check() else "stalemate"
        if self.half >= 100:
            return "draw-50"
        if self.insufficient_material():
            return "draw-material"
        if self.is_repetition(3):
            return "draw-repetition"
        return "ongoing"

    # ------------------------------------------------------------- SAN / UCI
    def move_to_uci(self, move: tuple[int, int, int]) -> str:
        frm, to, promo = move
        s = sq_name(frm) + sq_name(to)
        if promo:
            s += PIECE_LETTER[promo].lower()
        return s

    def uci_to_move(self, uci: str) -> tuple[int, int, int]:
        uci = uci.strip().lower()
        if len(uci) not in (4, 5):
            raise ValueError(f"Invalid UCI move: {uci!r}")
        frm = parse_sq(uci[0:2])
        to = parse_sq(uci[2:4])
        promo = LETTER_PIECE[uci[4].upper()] if len(uci) == 5 else 0
        return (frm, to, promo)

    def san(self, move: tuple[int, int, int]) -> str:
        """Render a legal move in Standard Algebraic Notation."""
        frm, to, promo = move
        b = self.b
        pc = b[frm]
        if not pc:
            raise ValueError("SAN: no piece on from-square")
        ptype = pc & 7
        is_ep = ptype == PAWN and to == self.ep and self.ep >= 0 and b[to] == 0 and (to & 7) != (frm & 7)
        capture = b[to] != 0 or is_ep

        if ptype == KING and abs(to - frm) == 2:
            s = "O-O" if to > frm else "O-O-O"
        elif ptype == PAWN:
            s = (chr(97 + (frm & 7)) + "x") if capture else ""
            s += sq_name(to)
            if promo:
                s += "=" + PIECE_LETTER[promo]
        else:
            s = PIECE_LETTER[ptype]
            # Disambiguation: which other pieces of the same type can legally
            # reach the same destination square?
            others = []
            for mv in self.legal_moves():
                f2, t2, p2 = mv
                if t2 != to or p2 != promo or f2 == frm:
                    continue
                pc2 = b[f2]
                if pc2 and (pc2 & 7) == ptype and ((pc2 & 8) >> 3) == (pc >> 3) and f2 != frm:
                    others.append(f2)
            if others:
                same_file = any((f2 & 7) == (frm & 7) for f2 in others)
                same_rank = any((f2 >> 4) == (frm >> 4) for f2 in others)
                if not same_file:
                    s += _SQUARE_NAMES[sq64(frm)][0]
                elif not same_rank:
                    s += _SQUARE_NAMES[sq64(frm)][1]
                else:
                    s += sq_name(frm)
            if capture:
                s += "x"
            s += sq_name(to)

        # Check / checkmate suffix
        self.make_move(move)
        if self.in_check(self.turn):
            if self.legal_moves():
                s += "+"
            else:
                s += "#"
        self.unmake_move()
        return s

    def parse_san(self, san: str, legal: list[tuple[int, int, int]] | None = None) -> tuple[int, int, int]:
        """Parse a SAN move (with or without check/annotation marks).

        ``legal`` may be passed to reuse an already-generated legal move list
        (used by the dataset builder to avoid regenerating moves twice).
        """
        if legal is None:
            legal = self.legal_moves()
        s = san.strip()
        s = s.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
        s = s.replace("e.p.", "").strip()
        s = s.rstrip("+#!?")
        if s in ("O-O", "O-O-O"):
            king_sq = self.kings[self.turn]
            step = 2 if s == "O-O" else -2
            target = (king_sq, king_sq + step, 0)
            for mv in legal:
                if mv == target:
                    return mv
            raise ValueError(f"Illegal castling move {san!r}")
        m = _SAN_RE.match(s)
        if not m:
            raise ValueError(f"Unparseable SAN: {san!r}")
        piece_ch = m.group("piece")
        ptype = LETTER_PIECE[piece_ch] if piece_ch else PAWN
        ff = m.group("from_file")
        fr = m.group("from_rank")
        dest = parse_sq(m.group("dest"))
        promo_ch = m.group("promo")
        promo = LETTER_PIECE[promo_ch.upper()] if promo_ch else 0
        if piece_ch == "P":
            ptype = PAWN

        candidates = []
        for mv in legal:
            frm, to, pr = mv
            if to != dest or pr != promo:
                continue
            pc = self.b[frm]
            if (pc & 7) != ptype:
                continue
            if ff and chr(97 + (frm & 7)) != ff:
                continue
            if fr and str((frm >> 4) + 1) != fr:
                continue
            candidates.append(mv)
        if len(candidates) != 1:
            raise ValueError(f"Illegal or ambiguous SAN {san!r} ({len(candidates)} matches)")
        return candidates[0]


# --------------------------------------------------------------------------
# Small convenience helpers
# --------------------------------------------------------------------------
def uci_to_token_move(uci: str) -> tuple[int, int, int]:
    """'e2e4' -> (frm, to, promo) using 0x88 squares."""
    frm = parse_sq(uci[0:2])
    to = parse_sq(uci[2:4])
    promo = LETTER_PIECE[uci[4].upper()] if len(uci) == 5 else 0
    return (frm, to, promo)


def result_to_score(result: str, color: int) -> float:
    """Map a PGN result to a score in [0, 1] from ``color``'s perspective."""
    if result == "1-0":
        return 1.0 if color == WHITE else 0.0
    if result == "0-1":
        return 1.0 if color == BLACK else 0.0
    return 0.5

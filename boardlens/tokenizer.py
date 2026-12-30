"""The language of chess and its tokenizer.

BoardLens does not use a text tokenizer.  It reads chess as two interleaved
languages that share one vocabulary:

**Move tokens** (0 .. 4351)
    Every move is one token, ``from * 64 + to`` for ordinary moves, plus a
    256-token block for promotions (from-rank 7 x to-rank 8 x 4 pieces).
    Only legal moves are ever scored, so the model's "vocabulary" at any
    position is the 20-40 legal moves available on the board.

**Board-lens tokens** (4353 .. 4392)
    The current position is serialised into 67 tokens: 64 square tokens
    (13 piece classes), a side-to-move token, a castling-rights token and an
    en-passant token.  These are prepended to the recent move history so the
    language model never has to hallucinate the board.

A sequence is laid out as::

    [64 square tokens][side][castling][ep][BOS][moves..., most recent last]

and the model predicts the next move token at the final real position.
"""

from __future__ import annotations

import numpy as np

from .chess import (
    BLACK, BISHOP, Board, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE, sq64, sq88,
)

# Move-token layout -----------------------------------------------------------
NONPROMO_TOKENS = 64 * 64            # 4096
PROMO_TOKENS = 8 * 8 * 4             # 256 (from rank 7, to rank 8, 4 pieces)
MOVE_VOCAB = NONPROMO_TOKENS + PROMO_TOKENS   # 4352

BOS_ID = MOVE_VOCAB                       # 4352 — start of move history
SQUARE_BASE = BOS_ID + 1                  # 4353 — 13 square/piece classes
N_SQUARE_CLASSES = 13
SIDE_BASE = SQUARE_BASE + N_SQUARE_CLASSES    # 4366 — 2 tokens
CASTLE_BASE = SIDE_BASE + 2                   # 4368 — 16 tokens
EP_BASE = CASTLE_BASE + 16                    # 4384 — 9 tokens (none + 8 files)
VOCAB_SIZE = EP_BASE + 9                      # 4393

PAD_ID = 0          # never a legal move (from == to), safe padding token
PROMO_ORDER = (KNIGHT, BISHOP, ROOK, QUEEN)   # pidx 0..3


# --------------------------------------------------------------------------
# Move tokens
# --------------------------------------------------------------------------
def move_to_id(move: tuple[int, int, int]) -> int:
    """Board move ``(frm, to, promo)`` (0x88 squares) -> move token id."""
    frm, to, promo = move
    f = sq64(frm)
    t = sq64(to)
    if promo:
        pidx = PROMO_ORDER.index(promo)
        return NONPROMO_TOKENS + (((f - 48) * 8 + (t - 56)) * 4 + pidx)
    return f * 64 + t


def id_to_move(tid: int) -> tuple[int, int, int]:
    """Move token id -> board move ``(frm, to, promo)`` (0x88 squares)."""
    if tid < NONPROMO_TOKENS:
        return (sq88(tid >> 6), sq88(tid & 63), 0)
    if tid >= MOVE_VOCAB:
        raise ValueError(f"Not a move token: {tid}")
    x = tid - NONPROMO_TOKENS
    pidx = x % 4
    x //= 4
    f = 48 + (x >> 3)
    t = 56 + (x & 7)
    return (sq88(f), sq88(t), PROMO_ORDER[pidx])


def legal_move_ids(board: Board) -> list[int]:
    """Move-token ids of all legal moves, in ``board.legal_moves()`` order."""
    return [move_to_id(m) for m in board.legal_moves()]


# --------------------------------------------------------------------------
# Board serialisation (packed into 34 bytes per position)
# --------------------------------------------------------------------------
# Square classes: 0 empty, 1..6 white P..K, 7..12 black P..K.
# Packing: 34 bytes = 32 bytes of 4-bit square classes (a1 low nibble first),
# byte 32 = turn | (castling << 1), byte 33 = 0 (no ep) or ep_file + 1.
PACKED_POSITION_BYTES = 34
POSITION_CODE_LENGTH = 67           # 64 squares + turn + castling + ep


def piece_class(pc: int) -> int:
    if pc == 0:
        return 0
    return (pc & 7) + (6 if pc & 8 else 0)


def pack_position(board: Board) -> bytes:
    """Serialise the current position of ``board`` into 34 compact bytes."""
    buf = bytearray(34)
    b = board.b
    for s in range(64):
        pc = b[(s >> 3) * 16 + (s & 7)]
        cls = piece_class(pc)
        if s & 1:
            buf[s >> 1] |= cls << 4
        else:
            buf[s >> 1] |= cls
    buf[32] = board.turn | (board.castling << 1)
    buf[33] = 0 if board.ep < 0 else (board.ep & 7) + 1
    return bytes(buf)


def unpack_position_codes(packed: np.ndarray) -> np.ndarray:
    """Unpack ``[N, 34]`` uint8 packed positions into ``[N, 67]`` codes.

    Codes are 0..12 for squares, then turn (0/1), castling (0..15), ep (0..8).
    """
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    low = packed[:, :32] & 0x0F
    high = packed[:, :32] >> 4
    squares = np.empty((packed.shape[0], 64), dtype=np.uint8)
    squares[:, 0::2] = low
    squares[:, 1::2] = high
    state = packed[:, 32]
    out = np.empty((packed.shape[0], POSITION_CODE_LENGTH), dtype=np.uint8)
    out[:, :64] = squares
    out[:, 64] = state & 1
    out[:, 65] = (state >> 1) & 15
    out[:, 66] = packed[:, 33]
    return out


def codes_to_tokens(codes: np.ndarray) -> np.ndarray:
    """``[N, 67]`` position codes -> ``[N, 67]`` token ids (int32)."""
    n = codes.shape[0]
    toks = np.empty((n, POSITION_CODE_LENGTH), dtype=np.int32)
    toks[:, :64] = codes[:, :64].astype(np.int32) + SQUARE_BASE
    toks[:, 64] = codes[:, 64].astype(np.int32) + SIDE_BASE
    toks[:, 65] = codes[:, 65].astype(np.int32) + CASTLE_BASE
    toks[:, 66] = codes[:, 66].astype(np.int32) + EP_BASE
    return toks


def board_lens_tokens(board: Board) -> list[int]:
    """The 67 board-lens tokens of a single position."""
    codes = np.frombuffer(pack_position(board), dtype=np.uint8)[None, :]
    return codes_to_tokens(unpack_position_codes(codes))[0].tolist()


# Sequence layout constants -----------------------------------------------
N_BOARD_TOKENS = POSITION_CODE_LENGTH          # 67
HISTORY_OFFSET = N_BOARD_TOKENS + 1            # 68 (BOS sits at index 67)
# max history moves kept in a training window, see data/model block size


def describe_vocab() -> dict:
    return {
        "move_tokens": MOVE_VOCAB,
        "bos": BOS_ID,
        "square_base": SQUARE_BASE,
        "side_base": SIDE_BASE,
        "castle_base": CASTLE_BASE,
        "ep_base": EP_BASE,
        "vocab_size": VOCAB_SIZE,
        "n_board_tokens": N_BOARD_TOKENS,
    }

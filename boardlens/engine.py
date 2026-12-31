"""BoardLens playing engine: language-model policy + value-guided look-ahead.

Two ways to play against the language model:

``lm``
    Pure next-move prediction.  The policy distribution over the legal moves
    is temperature-sampled (or argmaxed when ``temperature == 0``).  This is
    exactly the language model "speaking chess", no search at all.

``lookahead``
    A policy-guided alpha-beta search powered by the model's two heads.
    At every node the LM's policy ranks the legal moves (the top-``width``
    candidates plus tactical forcing moves are searched) and the LM's value
    head, blended with material balance, scores the leaves.  Iterative
    deepening goes up to ``depth`` plies within a wall-clock budget, with
    alpha-beta pruning, a transposition cache of network evaluations, batched
    leaf evaluation, a capture-only quiescence search (so captures and
    recaptures are resolved past the nominal depth), checkmate/stalemate/draw
    detection inside the tree and a principal variation for every root
    candidate.  This is AlphaZero's recipe in miniature: the LM supplies both
    the move priors and the positional value, while the search supplies
    concrete calculation (mates, captures, tactics).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .chess import Board, START_FEN, WHITE, BLACK, PAWN, PIECE_VALUE
from .model import GPT, GPTConfig
from .tokenizer import BOS_ID, board_lens_tokens, move_to_id

# Search constants
MATE_STEP = 0.001          # prefer faster mates / slower losses
MAX_PLY = 100
MATERIAL_SCALE = 3.5       # pawns per tanh unit for the material term
DEFAULT_MATERIAL_WEIGHT = 0.60
DEFAULT_TIME_LIMIT_MS = 6000.0
SEARCH_HISTORY = 16        # move-history tokens used for non-root node evals
QUIESCENCE_DEPTH = 4       # capture/evasion plies past the nominal depth
MAX_FORCING = 4            # extra forcing moves searched beyond the policy width
Q_MATE_BASE = 5.0          # quiescence checkmate magnitude (material-score units)
INF = 1e9

# Signed white-minus-black piece values indexed by piece code (0..15).
_SIGNED_VALUE = [0] * 16
for _pc in range(1, 16):
    _pt = _pc & 7
    if _pt in PIECE_VALUE:
        _v = PIECE_VALUE[_pt]
        _SIGNED_VALUE[_pc] = -_v if _pc & 8 else _v


class _SearchTimeout(Exception):
    """Raised internally when the wall-clock search budget runs out."""


def _expected_score(value: np.ndarray) -> float:
    """win + 0.5 * draw from a (loss, draw, win) probability vector."""
    return float(value[2] + 0.5 * value[1])


def _signed_material(board: Board) -> int:
    """White-minus-black material in pawn points."""
    diff = 0
    b = board.b
    sv = _SIGNED_VALUE
    for rank in range(8):
        base = rank * 16
        for f in range(8):
            pc = b[base + f]
            if pc:
                diff += sv[pc]
    return diff


def _material_points(board: Board) -> int:
    """Material balance in pawns from the side to move's point of view."""
    diff = _signed_material(board)
    return diff if board.turn == WHITE else -diff


def _material_score(board: Board) -> float:
    """Material balance from the side to move's point of view, in [-1, 1]."""
    return math.tanh(_material_points(board) / MATERIAL_SCALE)


def _is_capture_or_promo(board: Board, mv: tuple) -> bool:
    """True for captures (including en passant) and pawn promotions."""
    frm, to, promo = mv
    if promo:
        return True
    if board.b[to]:
        return True
    pc = board.b[frm]
    return ((pc & 7) == PAWN and board.ep >= 0 and to == board.ep
            and (to & 7) != (frm & 7))


def _node_status(board: Board) -> tuple[str, list]:
    """Status + legal moves with a single move-generation call."""
    legal = board.legal_moves()
    if not legal:
        return ("checkmate" if board.in_check() else "stalemate"), legal
    if board.half >= 100 or board.insufficient_material() or board.is_repetition(3):
        return "draw", legal
    return "ongoing", legal


class BoardLensEngine:
    def __init__(self, model_path: str, threads: int | None = None):
        if threads is not None and threads > 0:
            torch.set_num_threads(threads)
        self.model, self.meta = GPT.load(model_path)
        self.model.eval()
        self.cfg: GPTConfig = self.model.cfg
        self.max_history: int = self.cfg.max_history
        self.model_path = str(model_path)

    # ------------------------------------------------------------------
    # Snapshots & batched evaluation
    # ------------------------------------------------------------------
    def _snapshot(self, board: Board, history_ids: list[int], legal: list | None = None) -> dict:
        toks = board_lens_tokens(board)
        hist = history_ids[-self.max_history:] if self.max_history > 0 else []
        seq = toks + [BOS_ID] + hist
        if legal is None:
            legal = board.legal_moves()
        if legal:
            terminal = None
        else:
            terminal = "checkmate" if board.in_check() else "stalemate"
        return {
            "seq": seq,
            "last": len(seq) - 1,
            "moves": legal,
            "uci": [board.move_to_uci(m) for m in legal],
            "legal_ids": [move_to_id(m) for m in legal],
            "terminal": terminal,
        }

    @torch.no_grad()
    def _eval_snaps(self, snaps: list[dict], need_policy: bool = True) -> list[dict]:
        """Run one batched forward pass over snapshots.

        With ``need_policy=False`` the legal-move logits are skipped and only
        the value head is computed (used for leaf evaluation in search).
        """
        N = len(snaps)
        if N == 0:
            return []
        T = max(s["last"] + 1 for s in snaps)
        idx = np.zeros((N, T), dtype=np.int64)
        last = np.empty(N, dtype=np.int64)
        for i, s in enumerate(snaps):
            seq = s["seq"]
            idx[i, :len(seq)] = seq
            last[i] = s["last"]

        hidx = torch.from_numpy(idx)
        hlast = torch.from_numpy(last)
        hidden = self.model.hidden(hidx)
        h_last = hidden[torch.arange(N), hlast]
        vprobs = torch.softmax(self.model.value_head(h_last).float(), dim=-1).numpy()
        probs = None
        if need_policy:
            lens = [len(s["legal_ids"]) for s in snaps]
            Lmax = max(1, max(lens))
            legal = np.zeros((N, Lmax), dtype=np.int64)
            mask = np.zeros((N, Lmax), dtype=bool)
            for i, s in enumerate(snaps):
                n = len(s["legal_ids"])
                if n:
                    legal[i, :n] = s["legal_ids"]
                    mask[i, :n] = True
            leg = torch.from_numpy(legal)
            msk = torch.from_numpy(mask)
            logits = self.model.policy_logits(h_last, leg, msk)
            probs = torch.softmax(logits.float(), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0).numpy()

        out = []
        for i, s in enumerate(snaps):
            n = len(s["legal_ids"])
            out.append({
                "probs": (probs[i, :n].astype(np.float64) if n
                          else np.zeros(0, dtype=np.float64)) if need_policy else None,
                "value": vprobs[i].astype(np.float64),
                "moves": s["moves"],
                "uci": s["uci"],
                "terminal": s["terminal"],
            })
        return out

    # ------------------------------------------------------------------
    # Public evaluation helpers
    # ------------------------------------------------------------------
    def _position_from_history(self, moves_uci: list[str] | None = None,
                               fen: str | None = None) -> tuple[Board, list[int]]:
        board = Board(fen or START_FEN)
        history: list[int] = []
        for uci in (moves_uci or []):
            mv = board.uci_to_move(uci)
            if mv not in board.legal_moves():
                raise ValueError(f"Illegal move {uci!r} in history")
            board.make_move(mv)
            history.append(move_to_id(mv))
        return board, history

    def analyze(self, moves_uci: list[str] | None = None, fen: str | None = None,
                top: int = 5) -> dict:
        """Policy + value read-out for a position (for the UI / CLI)."""
        board, history = self._position_from_history(moves_uci, fen)
        status = board.status()
        snap = self._snapshot(board, history)
        res = self._eval_snaps([snap])[0]
        order = np.argsort(-res["probs"])[:top] if len(res["probs"]) else []
        policy = []
        for i in order:
            mv = res["moves"][int(i)]
            policy.append({
                "uci": res["uci"][int(i)],
                "san": board.san(mv),
                "prob": float(res["probs"][int(i)]),
            })
        return {
            "fen": board.fen(),
            "turn": "w" if board.turn == WHITE else "b",
            "status": status,
            "terminal": bool(res["terminal"]),
            "value": {
                "loss": float(res["value"][0]),
                "draw": float(res["value"][1]),
                "win": float(res["value"][2]),
                "expected": _expected_score(res["value"]),
            },
            "policy": policy,
            "legal_count": len(res["moves"]),
        }

    # ------------------------------------------------------------------
    # Move selection
    # ------------------------------------------------------------------
    def choose_move(self, moves_uci: list[str] | None = None, fen: str | None = None,
                    mode: str = "lm", temperature: float = 0.7, top_k: int = 0,
                    top_p: float = 0.95, depth: int = 4, width: int = 6,
                    prior_weight: float = 0.05, seed: int | None = None,
                    material_weight: float = DEFAULT_MATERIAL_WEIGHT,
                    time_limit_ms: float = DEFAULT_TIME_LIMIT_MS) -> dict:
        """Pick a move for the side to move. Returns a rich result dict."""
        t0 = time.time()
        board, history = self._position_from_history(moves_uci, fen)
        if board.status() != "ongoing":
            raise ValueError(f"Game is already over ({board.status()})")
        rng = np.random.default_rng(seed)
        width = max(1, int(width))
        material_weight = float(min(max(material_weight, 0.0), 1.0))
        if mode == "lm" or depth <= 0:
            result = self._choose_lm(board, history, temperature, top_k, top_p, rng)
        else:
            result = self._choose_lookahead(
                board, history, depth, width, prior_weight, temperature, rng,
                material_weight=material_weight, time_limit_ms=time_limit_ms,
            )
        result["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
        result["mode"] = "lm" if (mode == "lm" or depth <= 0) else "lookahead"
        return result

    def _choose_lm(self, board, history, temperature, top_k, top_p, rng) -> dict:
        snap = self._snapshot(board, history)
        res = self._eval_snaps([snap])[0]
        probs = res["probs"]
        moves = res["moves"]
        pick = self._sample_index(probs, temperature, top_k, top_p, rng)
        mv = moves[pick]
        order = np.argsort(-probs)[:5]
        top_policy = [
            {"uci": res["uci"][int(i)], "san": board.san(moves[int(i)]), "prob": float(probs[int(i)])}
            for i in order
        ]
        return {
            "move": mv,
            "uci": board.move_to_uci(mv),
            "san": board.san(mv),
            "nodes": 1,
            "temperature": temperature,
            "value": {"loss": float(res["value"][0]), "draw": float(res["value"][1]),
                      "win": float(res["value"][2]), "expected": _expected_score(res["value"])},
            "policy": top_policy,
            "candidates": [],
        }

    @staticmethod
    def _sample_index(probs: np.ndarray, temperature: float, top_k: int, top_p: float, rng) -> int:
        n = len(probs)
        if n == 0:
            raise ValueError("no legal moves")
        if temperature is None or temperature <= 1e-6:
            return int(np.argmax(probs))
        logits = np.log(np.clip(probs, 1e-12, 1.0)) / float(temperature)
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        order = np.argsort(-p)
        keep = np.zeros(n, dtype=bool)
        if top_k and top_k > 0:
            keep[order[:top_k]] = True
        else:
            keep[:] = True
        if top_p < 1.0:
            cum = np.cumsum(p[order])
            cutoff = int(np.searchsorted(cum, top_p)) + 1
            cutoff = min(max(cutoff, 1), n)
            keep_p = np.zeros(n, dtype=bool)
            keep_p[order[:cutoff]] = True
            keep &= keep_p
        if not keep.any():
            keep[order[0]] = True
        p = np.where(keep, p, 0.0)
        p /= p.sum()
        return int(rng.choice(n, p=p))

    # ------------------------------------------------------------------
    # Look-ahead search: iterative-deepening alpha-beta + quiescence
    # ------------------------------------------------------------------
    def _candidates(self, board: Board, moves: list, probs: np.ndarray, width: int,
                    max_forcing: int = MAX_FORCING, check_all: bool = False) -> list[int]:
        """Top-``width`` policy moves plus forcing moves (captures, promotions, checks).

        At internal nodes only captures and promotions are added without a
        policy requirement; at the root (``check_all=True``) checking moves are
        added too, which is cheap for a single position and catches tactical
        shots the policy might rank low.
        """
        n = len(moves)
        if n == 0:
            return []
        order = np.argsort(-probs)
        chosen = [int(i) for i in order[: min(width, n)]]
        in_chosen = set(chosen)
        extras = []
        b = board.b
        for i, mv in enumerate(moves):
            if i in in_chosen:
                continue
            frm, to, promo = mv
            pc = b[frm]
            victim = b[to]
            is_capture = victim != 0
            if (not is_capture and (pc & 7) == PAWN and board.ep >= 0
                    and to == board.ep and (to & 7) != (frm & 7)):
                is_capture = True
            gives_check = False
            if check_all and not (is_capture or promo):
                board.make_move(mv)
                gives_check = board.in_check()
                board.unmake_move()
            if not (is_capture or promo or gives_check):
                continue
            victim_val = PIECE_VALUE[victim & 7] if victim else (1 if is_capture else 0)
            gain = victim_val - 0.15 * PIECE_VALUE[pc & 7]
            if promo:
                gain += 8.0
            extras.append((gain + (0.6 if gives_check else 0.0) + 0.5 * float(probs[i]), i))
        extras.sort(key=lambda t: t[0], reverse=True)
        chosen.extend(i for _, i in extras[:max_forcing])
        return chosen

    @staticmethod
    def _horizon_mates(board: Board, moves: list, cand: list[int],
                       limit: int = 3) -> tuple[list[int], list[int]]:
        """Find quiet legal moves that checkmate in one (cheap horizon scan).

        Returns the extended candidate list and the indices of the mating
        moves so the caller can search them first.  Quiet checks that are not
        mates are left to the policy/forcing candidates because searching
        every check at the horizon is expensive.
        """
        have = set(cand)
        mates: list[int] = []
        b = board.b
        for i, mv in enumerate(moves):
            if i in have:
                continue
            frm, to, promo = mv
            if promo or b[to]:
                continue  # captures and promotions are already candidates
            if (b[frm] & 7) == PAWN and board.ep >= 0 and to == board.ep and (to & 7) != (frm & 7):
                continue  # en passant is a capture
            board.make_move(mv)
            try:
                if board.in_check() and not board.legal_moves():
                    mates.append(i)
                    if len(mates) >= limit:
                        break
            finally:
                board.unmake_move()
        if not mates:
            return cand, []
        return list(cand) + [i for i in mates if i not in have], mates

    @staticmethod
    def _order_moves(board: Board, moves: list, probs: np.ndarray, cand: list[int]) -> list[int]:
        """Heuristic move ordering for alpha-beta: policy + captures + promotions."""
        b = board.b

        def key(i: int) -> float:
            frm, to, promo = moves[i]
            pc = b[frm]
            victim = b[to]
            s = float(probs[i])
            if victim:
                s += 0.08 * (PIECE_VALUE[victim & 7] - 0.2 * PIECE_VALUE[pc & 7]) / 9.0 + 0.04
            elif promo:
                s += 0.10
            elif ((pc & 7) == PAWN and board.ep >= 0 and to == board.ep
                  and (to & 7) != (frm & 7)):
                s += 0.05
            return s

        return sorted(cand, key=key, reverse=True)

    @staticmethod
    def _replay_pv(board: Board, pv: list[str]) -> list[str]:
        """Convert a UCI principal variation into SAN for display."""
        out: list[str] = []
        made = 0
        try:
            for u in pv:
                if u == "#":
                    if not out or not out[-1].endswith("#"):
                        out.append("#")
                    continue
                if u == "=":
                    if not out or not out[-1].endswith("="):
                        out.append("=")
                    continue
                mv = board.uci_to_move(u)
                out.append(board.san(mv))
                board.make_move(mv)
                made += 1
        except Exception:  # noqa: BLE001 - a malformed PV entry should never break a move
            pass
        finally:
            for _ in range(made):
                board.unmake_move()
        return out

    def _choose_lookahead(self, board, history, depth, width, prior_weight, temperature, rng,
                          material_weight: float = DEFAULT_MATERIAL_WEIGHT,
                          time_limit_ms: float = DEFAULT_TIME_LIMIT_MS) -> dict:
        H = min(self.max_history, SEARCH_HISTORY) if self.max_history > 0 else 0
        status, legal = _node_status(board)
        root_snap = self._snapshot(board, history, legal)
        root = self._eval_snaps([root_snap])[0]
        root_probs = root["probs"]
        root_moves = root["moves"]
        cand_idx = self._candidates(board, root_moves, root_probs, width, check_all=True)

        max_depth = max(1, int(depth))
        deadline = time.monotonic() + max(0.05, float(time_limit_ms) / 1000.0)
        stats = {"nodes": 1, "evals": 1, "cache_hits": 0, "qnodes": 0}
        cache: dict[tuple, tuple] = {(board.zobrist, tuple(history)): (root_probs, root["value"])}
        tt_move: dict[tuple, tuple] = {}
        wm = float(material_weight)
        wnn = 1.0 - wm

        # ------------------------------------------------------------ helpers
        def eval_node(b_: Board, hist_: list[int], legal_: list | None, need_policy: bool):
            """Cached network evaluation for a node (policy + value or value only)."""
            key = (b_.zobrist, tuple(hist_))
            ent = cache.get(key)
            if ent is not None and (not need_policy or ent[0] is not None):
                stats["cache_hits"] += 1
                return ent[0], ent[1]
            snap = self._snapshot(b_, hist_, legal_)
            res = self._eval_snaps([snap], need_policy=need_policy)[0]
            probs = res["probs"] if need_policy else (ent[0] if ent is not None else None)
            val = res["value"]
            cache[key] = (probs, val)
            stats["evals"] += 1
            return probs, val

        def qsearch(alpha: float, beta: float, ply: int, qdepth: int,
                    pre_legal: list | None = None) -> float:
            """Capture-only quiescence search in material-score units [-1, 1].

            Returns the material outcome from the side to move's perspective.
            Check evasions are searched (no stand-pat while in check) and
            checkmate is scored far outside the normal range.
            """
            if time.monotonic() > deadline:
                raise _SearchTimeout
            stats["qnodes"] += 1
            in_check = board.in_check()
            if in_check:
                legal_q = pre_legal if pre_legal is not None else board.legal_moves()
                if not legal_q:
                    return -(Q_MATE_BASE + (MAX_PLY - min(ply, MAX_PLY)) * MATE_STEP)
                if qdepth <= 0:
                    return math.tanh(_material_points(board) / MATERIAL_SCALE)
                # Order evasions: captures / promotions first, then quiet escapes.
                b = board.b
                moves_q = sorted(
                    legal_q,
                    key=lambda mv: ((PIECE_VALUE[b[mv[1]] & 7] if b[mv[1]] else 0)
                                    + (8 if mv[2] else 0)),
                    reverse=True,
                )
                best = -INF
                for mv in moves_q:
                    board.make_move(mv)
                    try:
                        sc = -qsearch(-beta, -alpha, ply + 1, qdepth - 1)
                    finally:
                        board.unmake_move()
                    if sc > best:
                        best = sc
                    if best > alpha:
                        alpha = best
                    if alpha >= beta:
                        break
                return best

            stand = math.tanh(_material_points(board) / MATERIAL_SCALE)
            if qdepth <= 0 or stand >= beta:
                return stand
            if stand > alpha:
                alpha = stand
            best = stand
            if pre_legal is not None:
                caps = [mv for mv in pre_legal if _is_capture_or_promo(board, mv)]
            else:
                caps = board.legal_captures()
            if not caps:
                return best
            b = board.b

            def cap_key(mv):
                victim = b[mv[1]]
                vv = PIECE_VALUE[victim & 7] if victim else 1
                return vv + (8 if mv[2] else 0) - 0.1 * PIECE_VALUE[b[mv[0]] & 7]

            moves_q = sorted(caps, key=cap_key, reverse=True)
            for mv in moves_q:
                board.make_move(mv)
                try:
                    sc = -qsearch(-beta, -alpha, ply + 1, qdepth - 1)
                finally:
                    board.unmake_move()
                if sc > best:
                    best = sc
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best

        def leaf_score(alpha: float, beta: float, ply: int, val: np.ndarray,
                       pre_legal: list | None = None) -> float:
            """Blend the value head (positional) with the quiescence material result."""
            nn = 2.0 * float(val[2] + 0.5 * val[1]) - 1.0
            if wm <= 0.0:
                return nn
            qa = (alpha - wnn * nn) / wm
            qb = (beta - wnn * nn) / wm
            q = qsearch(qa, qb, ply, QUIESCENCE_DEPTH, pre_legal=pre_legal)
            return wm * q + wnn * nn

        # ------------------------------------------------------- negamax search
        def search(d_: int, alpha: float, beta: float, ply: int, hist: list[int]):
            if time.monotonic() > deadline:
                raise _SearchTimeout
            st, lm = _node_status(board)
            if st != "ongoing":
                stats["nodes"] += 1
                if st == "checkmate":
                    return -(1.0 + (MAX_PLY - min(ply, MAX_PLY)) * MATE_STEP), ["#"]
                return 0.0, ["="]

            if d_ <= 0:
                _, val = eval_node(board, hist, lm, False)
                stats["nodes"] += 1
                return leaf_score(alpha, beta, ply, val, pre_legal=lm), []

            probs, val = eval_node(board, hist, lm, True)
            stats["nodes"] += 1
            moves = lm
            node_key = (board.zobrist, tuple(hist))
            cand0 = self._candidates(board, moves, probs, width)
            mate_moves: list[int] = []
            if d_ == 1:
                cand0, mate_moves = self._horizon_mates(board, moves, cand0)
            cand = self._order_moves(board, moves, probs, cand0)
            if mate_moves:
                # A mating move is an immediate win: search it before all else.
                prefer = set(mate_moves)
                cand = [ci for ci in cand if ci in prefer] + [ci for ci in cand if ci not in prefer]
            tm = tt_move.get(node_key)
            if tm is not None and len(cand) > 1:
                for pos, ci in enumerate(cand):
                    if moves[ci] == tm:
                        if pos:
                            cand = [ci] + cand[:pos] + cand[pos + 1:]
                        break

            if d_ == 1:
                # Last main-search ply: the LM's value at this node is the
                # positional term; the material component of the leaf is
                # resolved by the capture quiescence search, which is cheap
                # and needs no extra network evaluations.
                nn_node = 2.0 * float(val[2] + 0.5 * val[1]) - 1.0
                best = -INF
                best_pv: list[str] = []
                best_mv = None
                if wm > 0.0:
                    for i in cand:
                        if time.monotonic() > deadline:
                            raise _SearchTimeout
                        mv = moves[i]
                        uci = board.move_to_uci(mv)
                        board.make_move(mv)
                        try:
                            st2, lm2 = _node_status(board)
                            if st2 != "ongoing":
                                if st2 == "checkmate":
                                    child_score = -(1.0 + (MAX_PLY - min(ply + 1, MAX_PLY)) * MATE_STEP)
                                else:
                                    child_score = 0.0
                                score = -child_score
                                pv = [uci, "#" if st2 == "checkmate" else "="]
                            else:
                                # At the child, material q is from the child's
                                # perspective; the positional term is the
                                # negated value-head score of this node.
                                # node score = -child_score = wnn*nn - wm*q.
                                qa = (wnn * nn_node - beta) / wm
                                qb = (wnn * nn_node - alpha) / wm
                                q = qsearch(qa, qb, ply + 1, QUIESCENCE_DEPTH, pre_legal=lm2)
                                score = wnn * nn_node - wm * q
                                pv = [uci]
                        finally:
                            board.unmake_move()
                        if score > best:
                            best = score
                            best_pv = pv
                            best_mv = mv
                        if score > alpha:
                            alpha = score
                        if alpha >= beta:
                            break
                else:
                    # Degenerate pure-neural mode (material_weight == 0):
                    # evaluate the children with the value head in one batch.
                    children = []
                    snaps = []
                    for i in cand:
                        if time.monotonic() > deadline:
                            raise _SearchTimeout
                        mv = moves[i]
                        uci = board.move_to_uci(mv)
                        mid = move_to_id(mv)
                        board.make_move(mv)
                        try:
                            st2, lm2 = _node_status(board)
                            if st2 != "ongoing":
                                term = -(1.0 + (MAX_PLY - min(ply + 1, MAX_PLY)) * MATE_STEP) \
                                    if st2 == "checkmate" else 0.0
                                children.append({"uci": uci, "i": i, "term": term, "st": st2})
                            else:
                                h2 = (hist + [mid])[-H:] if H > 0 else []
                                key = (board.zobrist, tuple(h2))
                                ent = cache.get(key)
                                if ent is not None:
                                    stats["cache_hits"] += 1
                                    children.append({"uci": uci, "i": i, "term": None,
                                                     "val": ent[1], "key": key})
                                else:
                                    snaps.append(self._snapshot(board, h2, lm2))
                                    children.append({"uci": uci, "i": i, "term": None,
                                                     "key": key, "slot": len(snaps) - 1})
                        finally:
                            board.unmake_move()
                    if snaps:
                        results = self._eval_snaps(snaps, need_policy=False)
                        stats["evals"] += len(snaps)
                        for ch in children:
                            if "slot" in ch:
                                res = results[ch["slot"]]
                                ch["val"] = res["value"]
                                cache[ch["key"]] = (None, res["value"])
                    for ch in children:
                        if ch["term"] is not None:
                            score = -ch["term"]
                            pv = [ch["uci"], "#" if ch["st"] == "checkmate" else "="]
                            mv_ch = moves[ch["i"]]
                        else:
                            valc = ch["val"]
                            nnc = 2.0 * float(valc[2] + 0.5 * valc[1]) - 1.0
                            score = -nnc
                            pv = [ch["uci"]]
                            mv_ch = moves[ch["i"]]
                        if score > best:
                            best = score
                            best_pv = pv
                            best_mv = mv_ch
                        if score > alpha:
                            alpha = score
                        if alpha >= beta:
                            break
                if best_mv is not None:
                    tt_move[node_key] = best_mv
                return best, best_pv

            best = -INF
            best_pv = []
            best_mv = None
            for i in cand:
                mv = moves[i]
                uci = board.move_to_uci(mv)
                mid = move_to_id(mv)
                board.make_move(mv)
                try:
                    h2 = (hist + [mid])[-H:] if H > 0 else []
                    child_score, child_pv = search(d_ - 1, -beta, -alpha, ply + 1, h2)
                finally:
                    board.unmake_move()
                score = -child_score
                if score > best:
                    best = score
                    best_pv = [uci] + list(child_pv)
                    best_mv = mv
                if score > alpha:
                    alpha = score
                if alpha >= beta:
                    break
            if best_mv is not None:
                tt_move[node_key] = best_mv
            return best, best_pv

        # ------------------------------------------------- iterative deepening
        root_results: dict[int, tuple[float, list[str]]] = {}
        root_exact: dict[int, bool] = {}
        depth_reached = 0
        order = list(cand_idx)
        # With greedy (temperature 0) selection, non-best root moves are
        # searched with an alpha-beta window and many fail low cheaply.  With
        # sampling enabled every root candidate needs an exact score.
        use_root_window = (temperature is None or temperature <= 1e-6)
        # Any candidate that fails low by more than this margin cannot catch
        # up through the policy-prior term, so its (upper-bound) score is
        # safe to exclude from greedy selection.
        window_margin = 2.0 * float(prior_weight) + 0.02
        for d in range(1, max_depth + 1):
            cur: dict[int, tuple[float, list[str]]] = {}
            cur_exact: dict[int, bool] = {}
            try:
                if d > 1:
                    order = sorted(
                        cand_idx,
                        key=lambda i: (root_exact.get(i, False), root_results[i][0]),
                        reverse=True,
                    )
                alpha_root = -INF
                for i in order:
                    if time.monotonic() > deadline:
                        raise _SearchTimeout
                    mv = root_moves[i]
                    mid = move_to_id(mv)
                    board.make_move(mv)
                    try:
                        h2 = (history + [mid])[-H:] if H > 0 else []
                        if use_root_window and alpha_root > -INF:
                            beta_child = -alpha_root + window_margin
                            child_score, child_pv = search(d - 1, -INF, beta_child, 1, h2)
                            sc = -child_score
                            exact = sc > alpha_root - window_margin
                        else:
                            child_score, child_pv = search(d - 1, -INF, INF, 1, h2)
                            sc = -child_score
                            exact = True
                    finally:
                        board.unmake_move()
                    cur[i] = (sc, list(child_pv))
                    cur_exact[i] = exact
                    if sc > alpha_root:
                        alpha_root = sc
                root_results = cur
                root_exact = cur_exact
                depth_reached = d
            except _SearchTimeout:
                break

        if not root_results:
            # Tiny time budget: always return a real 1-ply + quiescence result.
            deadline = float("inf")
            cur = {}
            for i in cand_idx:
                mv = root_moves[i]
                mid = move_to_id(mv)
                board.make_move(mv)
                try:
                    h2 = (history + [mid])[-H:] if H > 0 else []
                    child_score, child_pv = search(0, -INF, INF, 1, h2)
                finally:
                    board.unmake_move()
                cur[i] = (-child_score, list(child_pv))
            root_results = cur
            root_exact = {i: True for i in cur}
            depth_reached = 1

        pvals = root_probs[cand_idx]
        p_sum = float(pvals.sum()) or 1.0
        q = np.zeros(len(cand_idx), dtype=np.float64)
        pv_list = []
        for j, i in enumerate(cand_idx):
            sc, child_pv = root_results[i]
            q[j] = min(1.0, max(0.0, 0.5 + 0.5 * sc))
            pv_list.append([root["uci"][i]] + child_pv if child_pv else [root["uci"][i]])
        scores = q + prior_weight * (pvals / p_sum)
        if temperature is not None and temperature > 1e-6:
            z = scores / max(temperature, 1e-3)
            z -= z.max()
            w = np.exp(z)
            w /= w.sum()
            choice = int(rng.choice(len(cand_idx), p=w))
        else:
            if use_root_window:
                allowed = [j for j, i in enumerate(cand_idx) if root_exact.get(i, True)]
                choice = max(allowed, key=lambda j: scores[j])
            else:
                choice = int(np.argmax(scores))

        pv_san_list = [self._replay_pv(board, pv) for pv in pv_list]
        cand_out = []
        for j, i in enumerate(cand_idx):
            m = root_moves[i]
            is_exact = bool(root_exact.get(i, True))
            cand_out.append({
                "uci": root["uci"][i],
                "san": board.san(m),
                "prob": float(root_probs[i]),
                "q": float(q[j]),
                "score": float(scores[j]),
                "bound": None if is_exact else "upper",
                "pv": pv_list[j],
                "pv_san": pv_san_list[j],
                "chosen": j == choice,
            })
        mv = root_moves[cand_idx[choice]]
        top_policy = [
            {"uci": root["uci"][int(i)], "san": board.san(root_moves[int(i)]),
             "prob": float(root_probs[int(i)])}
            for i in np.argsort(-root_probs)[:5]
        ]
        return {
            "move": mv,
            "uci": board.move_to_uci(mv),
            "san": board.san(mv),
            "nodes": stats["nodes"],
            "evals": stats["evals"],
            "cache_hits": stats["cache_hits"],
            "qnodes": stats["qnodes"],
            "depth": max_depth,
            "depth_reached": depth_reached,
            "width": width,
            "material_weight": material_weight,
            "time_limit_ms": float(time_limit_ms),
            "value": {"loss": float(root["value"][0]), "draw": float(root["value"][1]),
                      "win": float(root["value"][2]), "expected": _expected_score(root["value"])},
            "policy": top_policy,
            "candidates": cand_out,
        }

# ---------------------------------------------------------------------------
# Self-play / match utilities (used for engine-vs-engine evaluation)
# ---------------------------------------------------------------------------
def play_game(engine_white: BoardLensEngine, engine_black: BoardLensEngine,
              white_opts: dict | None = None, black_opts: dict | None = None,
              max_plies: int = 200, seed: int = 0) -> dict:
    """Play one game between two engine configurations. Returns result + moves."""
    white_opts = white_opts or {}
    black_opts = black_opts or {}
    board = Board(START_FEN)
    moves: list[str] = []
    sans: list[str] = []
    rng = np.random.default_rng(seed)
    for ply in range(max_plies):
        status = board.status()
        if status != "ongoing":
            break
        eng = engine_white if board.turn == WHITE else engine_black
        opts = white_opts if board.turn == WHITE else black_opts
        res = eng.choose_move(moves_uci=moves, seed=int(rng.integers(1 << 30)), **opts)
        mv = res["move"]
        sans.append(res["san"])
        moves.append(res["uci"])
        board.make_move(mv)
    status = board.status()
    if status == "checkmate":
        winner = "white" if board.turn == BLACK else "black"
        result = "1-0" if winner == "white" else "0-1"
    elif status == "ongoing":
        result = "*"   # hit ply limit
    else:
        result = "1/2-1/2"
    return {"result": result, "status": status, "moves": moves, "sans": sans, "fen": board.fen()}

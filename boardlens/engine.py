"""BoardLens playing engine: language-model policy + value-guided look-ahead.

Two ways to play against the language model:

``lm``
    Pure next-move prediction.  The policy distribution over the legal moves
    is temperature-sampled (or argmaxed when ``temperature == 0``).  This is
    exactly the language model "speaking chess", no search at all.

``lookahead``
    A small policy-guided search powered by the model's two heads.  The
    candidate moves are the top-``width`` moves according to the LM policy.
    Each candidate is scored by the value head on the resulting position,
    looking one move further ahead over the opponent's most likely replies
    (weighted by the opponent's policy).  The final score blends that
    look-ahead value with the policy prior.  It is AlphaZero's recipe in
    miniature — no hand-written evaluation function, everything comes from
    the trained network.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .chess import Board, START_FEN, WHITE, BLACK
from .model import GPT, GPTConfig
from .tokenizer import BOS_ID, board_lens_tokens, move_to_id


def _expected_score(value: np.ndarray) -> float:
    """win + 0.5 * draw from a (loss, draw, win) probability vector."""
    return float(value[2] + 0.5 * value[1])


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
    def _snapshot(self, board: Board, history_ids: list[int]) -> dict:
        toks = board_lens_tokens(board)
        hist = history_ids[-self.max_history:] if self.max_history > 0 else []
        seq = toks + [BOS_ID] + hist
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
    def _eval_snaps(self, snaps: list[dict]) -> list[dict]:
        """Run one batched forward pass over snapshots."""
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
        lens = [len(s["legal_ids"]) for s in snaps]
        Lmax = max(1, max(lens))
        legal = np.zeros((N, Lmax), dtype=np.int64)
        mask = np.zeros((N, Lmax), dtype=bool)
        for i, s in enumerate(snaps):
            n = len(s["legal_ids"])
            if n:
                legal[i, :n] = s["legal_ids"]
                mask[i, :n] = True

        hidx = torch.from_numpy(idx)
        hlast = torch.from_numpy(last)
        leg = torch.from_numpy(legal)
        msk = torch.from_numpy(mask)
        hidden = self.model.hidden(hidx)
        h_last = hidden[torch.arange(N), hlast]
        logits = self.model.policy_logits(h_last, leg, msk)
        probs = torch.softmax(logits.float(), dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0).numpy()
        vprobs = torch.softmax(self.model.value_head(h_last).float(), dim=-1).numpy()

        out = []
        for i, s in enumerate(snaps):
            n = len(s["legal_ids"])
            out.append({
                "probs": probs[i, :n].astype(np.float64) if n else np.zeros(0, dtype=np.float64),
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
                    top_p: float = 0.95, depth: int = 2, width: int = 6,
                    prior_weight: float = 0.10, seed: int | None = None) -> dict:
        """Pick a move for the side to move. Returns a rich result dict."""
        t0 = time.time()
        board, history = self._position_from_history(moves_uci, fen)
        if board.status() != "ongoing":
            raise ValueError(f"Game is already over ({board.status()})")
        rng = np.random.default_rng(seed)
        width = max(1, int(width))
        if mode == "lm" or depth <= 0:
            result = self._choose_lm(board, history, temperature, top_k, top_p, rng)
        else:
            result = self._choose_lookahead(board, history, depth, width, prior_weight, temperature, rng)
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

    def _choose_lookahead(self, board, history, depth, width, prior_weight, temperature, rng) -> dict:
        H = self.max_history
        root_snap = self._snapshot(board, history)
        root = self._eval_snaps([root_snap])[0]
        root_probs = root["probs"]
        root_moves = root["moves"]
        n_legal = len(root_probs)
        order = np.argsort(-root_probs)[: min(width, n_legal)]
        candidates = [int(i) for i in order]
        p_sum = float(root_probs[candidates].sum()) or 1.0
        nodes = 1

        def child_snap(hist, mv):
            board.make_move(mv)
            h2 = (hist + [move_to_id(mv)])[-H:] if H > 0 else []
            snap = self._snapshot(board, h2)
            board.unmake_move()
            return snap

        # Evaluate the position after each candidate move (opponent to move)
        child_snaps = [child_snap(history, root_moves[i]) for i in candidates]
        child_evals = self._eval_snaps(child_snaps)
        nodes += len(child_snaps)

        q = np.zeros(len(candidates), dtype=np.float64)
        pv = [None] * len(candidates)
        pv_san = [None] * len(candidates)
        for j, ce in enumerate(child_evals):
            if ce["terminal"] == "checkmate":
                q[j] = 1.0
                pv[j] = ["#"]
                pv_san[j] = ["#"]
            elif ce["terminal"] == "stalemate":
                q[j] = 0.5
                pv[j] = ["="]
                pv_san[j] = ["="]
            else:
                q[j] = 1.0 - _expected_score(ce["value"])

        if depth >= 2:
            # One more ply: expand the opponent's top-width replies.
            reply_info = []          # per candidate: (reply_indices, opp_probs, reply_sans)
            reply_snaps = []
            for j, i in enumerate(candidates):
                ce = child_evals[j]
                if ce["terminal"] is not None or len(ce["probs"]) == 0:
                    reply_info.append(None)
                    continue
                k = min(width, len(ce["probs"]))
                r_order = np.argsort(-ce["probs"])[:k]
                reps = [int(r) for r in r_order]
                board.make_move(root_moves[i])
                h2 = (history + [move_to_id(root_moves[i])])[-H:] if H > 0 else []
                rep_sans = []
                for r in reps:
                    m2 = ce["moves"][r]
                    rep_sans.append(board.san(m2))
                    board.make_move(m2)
                    h3 = (h2 + [move_to_id(m2)])[-H:] if H > 0 else []
                    reply_snaps.append(self._snapshot(board, h3))
                    board.unmake_move()
                board.unmake_move()
                reply_info.append((reps, ce["probs"][reps], rep_sans))
            reply_evals = self._eval_snaps(reply_snaps)
            nodes += len(reply_snaps)

            ptr = 0
            for j, i in enumerate(candidates):
                info = reply_info[j]
                if info is None:
                    continue  # terminal child already handled
                reps, rweights, rep_sans = info
                root_vals = np.empty(len(reps), dtype=np.float64)
                best_reply = None
                best_reply_san = None
                best_reply_val = 2.0
                for k in range(len(reps)):
                    re = reply_evals[ptr]
                    ptr += 1
                    if re["terminal"] == "checkmate":
                        rv = 0.0
                    elif re["terminal"] == "stalemate":
                        rv = 0.5
                    else:
                        rv = _expected_score(re["value"])   # root is to move at grandchild
                    root_vals[k] = rv
                    if rv < best_reply_val:
                        best_reply_val = rv
                        best_reply = child_evals[j]["uci"][reps[k]]
                        best_reply_san = rep_sans[k]
                w = rweights / max(float(rweights.sum()), 1e-12)
                mean_val = float(np.dot(w, root_vals))
                min_val = float(root_vals.min())
                # blend opponent-policy expectation with worst case among the
                # opponent's plausible replies
                q[j] = 0.5 * mean_val + 0.5 * min_val
                pv[j] = [board.move_to_uci(root_moves[i]), best_reply]
                pv_san[j] = [board.san(root_moves[i]), best_reply_san]

        # Blend look-ahead value with the policy prior.
        p_norm = root_probs[candidates] / p_sum
        scores = q + prior_weight * p_norm
        if temperature is not None and temperature > 1e-6:
            z = scores / max(temperature, 1e-3)
            z -= z.max()
            w = np.exp(z)
            w /= w.sum()
            choice = int(rng.choice(len(candidates), p=w))
        else:
            choice = int(np.argmax(scores))

        mv = root_moves[candidates[choice]]
        cand_out = []
        for j, i in enumerate(candidates):
            m = root_moves[i]
            cand_out.append({
                "uci": root["uci"][i],
                "san": board.san(m),
                "prob": float(root_probs[i]),
                "q": float(q[j]),
                "score": float(scores[j]),
                "pv": pv[j],
                "pv_san": pv_san[j],
                "chosen": j == choice,
            })
        top_policy = [
            {"uci": root["uci"][int(i)], "san": board.san(root_moves[int(i)]), "prob": float(root_probs[int(i)])}
            for i in np.argsort(-root_probs)[:5]
        ]
        return {
            "move": mv,
            "uci": board.move_to_uci(mv),
            "san": board.san(mv),
            "nodes": nodes,
            "depth": depth,
            "width": width,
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

"""Local web app for BoardLens: serves the board UI and the JSON API.

Run::

    python -m boardlens.server --model checkpoints/finetune/final.pt --port 8000

API
---
``GET  /api/meta``              model + dataset information for the UI
``POST /api/state``             {moves:[uci,...]} -> full position/UI state
``POST /api/engine``            {moves, mode, temperature, depth, width}
                                -> engine move + analysis + resulting state
``POST /api/analyze``           {moves, top} -> LM policy + value for a position
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import random
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .chess import BLACK, WHITE, BISHOP, KING, KNIGHT, PAWN, QUEEN, ROOK, Board, START_FEN
from .engine import BoardLensEngine

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"

PIECE_VALUE = {PAWN: 1, KNIGHT: 3, BISHOP: 3, ROOK: 5, QUEEN: 9, KING: 0}
PIECE_CHAR = {PAWN: "p", KNIGHT: "n", BISHOP: "b", ROOK: "r", QUEEN: "q", KING: "k"}
MAX_MOVES = 2000


# ==========================================================================
# Game state helpers
# ==========================================================================
def _sanitize_moves(raw) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("'moves' must be a list of UCI strings")
    if len(raw) > MAX_MOVES:
        raise ValueError("too many moves")
    out = []
    for m in raw:
        if not isinstance(m, str):
            raise ValueError("moves must be strings")
        s = m.strip().lower()
        if len(s) not in (4, 5):
            raise ValueError(f"invalid move: {m!r}")
        out.append(s)
    return out


def status_text(status: str, turn: int, check: bool) -> str:
    if status == "checkmate":
        winner = "Black" if turn == WHITE else "White"
        return f"Checkmate — {winner} wins"
    if status == "stalemate":
        return "Stalemate — draw"
    if status == "draw-50":
        return "Draw by fifty-move rule"
    if status == "draw-material":
        return "Draw by insufficient material"
    if status == "draw-repetition":
        return "Draw by threefold repetition"
    base = "White to move" if turn == WHITE else "Black to move"
    return base + (" · Check" if check else "")


def compute_state(moves_uci: list[str]) -> dict:
    """Replay the game from the initial position and build the UI state."""
    moves = _sanitize_moves(moves_uci)
    board = Board(START_FEN)
    sans: list[str] = []
    canon: list[str] = []
    captured: dict[str, list[str]] = {"w": [], "b": []}
    cap_value = {"w": 0, "b": 0}

    for uci in moves:
        legal = board.legal_moves()
        mv = board.uci_to_move(uci)
        if mv not in legal:
            raise ValueError(f"Illegal move at ply {len(canon) + 1}: {uci}")
        # captured piece (including en passant)
        pc = board.b[mv[0]]
        mover_color = board.turn
        cap_pc = 0
        if (pc & 7) == PAWN and mv[1] == board.ep and board.b[mv[1]] == 0 and (mv[1] & 7) != (mv[0] & 7):
            cap_pc = board.b[mv[1] - 16 if mover_color == WHITE else mv[1] + 16]
        elif board.b[mv[1]]:
            cap_pc = board.b[mv[1]]
        if cap_pc:
            key = "w" if mover_color == WHITE else "b"
            captured[key].append(PIECE_CHAR[cap_pc & 7])
            cap_value[key] += PIECE_VALUE[cap_pc & 7]
        sans.append(board.san(mv))
        board.make_move(mv)
        canon.append(board.move_to_uci(mv))

    order = "pnbrqk"
    for k in ("w", "b"):
        captured[k].sort(key=lambda c: (order.index(c) if c in order else 9))
    status = board.status()
    check = board.in_check()
    over = status != "ongoing"
    if status == "checkmate":
        result = "0-1" if board.turn == WHITE else "1-0"
    elif over:
        result = "1/2-1/2"
    else:
        result = "*"
    legal = [board.move_to_uci(m) for m in board.legal_moves()]
    return {
        "moves": canon,
        "sans": sans,
        "fen": board.fen(),
        "turn": "w" if board.turn == WHITE else "b",
        "ply": len(canon),
        "status": status,
        "status_text": status_text(status, board.turn, check),
        "over": over,
        "result": result,
        "check": check,
        "legal": legal,
        "last_move": canon[-1] if canon else None,
        "captured": captured,
        # remaining piece value: 39 = 8+8+2*3+2*3+2*5+9 per side.
        # cap_value[color] is the value that colour has captured from the opponent.
        "material": {"w": 39 - cap_value["b"], "b": 39 - cap_value["w"],
                     "diff": cap_value["w"] - cap_value["b"]},
        "captured_value": cap_value,
    }


# ==========================================================================
# Application state (model + dataset info)
# ==========================================================================
class App:
    def __init__(self, model_path: str, threads: int, verbose: bool = False):
        self.model_path = model_path
        self.verbose = verbose
        self.lock = threading.Lock()
        self.engine: BoardLensEngine | None = None
        self.load_error: str | None = None
        t0 = time.time()
        try:
            self.engine = BoardLensEngine(model_path, threads=threads)
            self.load_seconds = round(time.time() - t0, 2)
        except Exception as e:  # noqa: BLE001
            self.load_error = f"{type(e).__name__}: {e}"
            self.load_seconds = None

    def dataset_reports(self) -> dict:
        out = {}
        for name, filename in (("pretrain", "pretrain_dataset_meta.json"), ("finetune", "finetune_dataset_meta.json")):
            for folder in (ROOT / "logs", ROOT / "checkpoints" / "finetune", ROOT / "checkpoints" / "pretrain"):
                p = folder / filename
                if p.exists():
                    try:
                        m = json.loads(p.read_text(encoding="utf-8"))
                        out[name] = {k: m.get(k) for k in (
                            "games_ok", "positions", "train_positions", "val_positions",
                            "avg_plies_per_game", "avg_legal_moves", "median_min_elo",
                            "mean_year", "year_range", "results", "pool_stats",
                        )}
                        break
                    except Exception:  # noqa: BLE001
                        pass
        # also look for full meta.json inside data/processed if present locally
        for name in ("pretrain", "finetune"):
            if name not in out:
                p = ROOT / "data" / "processed" / name / "meta.json"
                if p.exists():
                    try:
                        m = json.loads(p.read_text(encoding="utf-8"))
                        out[name] = {k: m.get(k) for k in (
                            "games_ok", "positions", "train_positions", "val_positions",
                            "avg_plies_per_game", "avg_legal_moves", "median_min_elo",
                            "mean_year", "year_range", "results",
                        )}
                    except Exception:  # noqa: BLE001
                        pass
        return out

    def meta(self) -> dict:
        info: dict = {
            "loaded": self.engine is not None,
            "model_path": self.model_path,
            "load_error": self.load_error,
            "load_seconds": self.load_seconds,
            "datasets": self.dataset_reports(),
            "defaults": {"mode": "lookahead", "temperature": 0.0, "depth": 3, "width": 6},
        }
        if self.engine is not None:
            cfg = self.engine.cfg
            extra = self.engine.meta or {}
            info.update({
                "params_total": self.engine.model.num_params(),
                "params_non_embedding": self.engine.model.num_params(non_embedding=True),
                "config": cfg.to_dict(),
                "vocab": {"move_tokens": 4352, "board_tokens": 67, "total": cfg.vocab_size},
                "training": {
                    "step": extra.get("step"),
                    "val": extra.get("val"),
                    "dataset": extra.get("dataset"),
                    "run": extra.get("run"),
                },
            })
        return info


APP: App | None = None


# ==========================================================================
# HTTP handler
# ==========================================================================
class Handler(BaseHTTPRequestHandler):
    server_version = "BoardLens/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003
        if APP is not None and APP.verbose:
            super().log_message(fmt, *args)

    # ------------------------------------------------------------ responses
    def _send_bytes(self, data: bytes, content_type: str, code: int = 200, cache: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj, code: int = 200):
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(data, "application/json; charset=utf-8", code)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("bad Content-Length")
        if length > 1_000_000:
            raise ValueError("request too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            raise ValueError("invalid JSON body")
        if not isinstance(body, dict):
            raise ValueError("JSON body must be an object")
        return body

    # ---------------------------------------------------------------- GET
    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/meta":
            return self._send_json(APP.meta() if APP else {"loaded": False})
        if path == "/api/health":
            return self._send_json({"ok": True})
        if path == "/favicon.ico":
            path = "/favicon.svg"
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            return self._send_bytes(b"Not found", "text/plain; charset=utf-8", 404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
            ctype += "; charset=utf-8"
        return self._send_bytes(target.read_bytes(), ctype)

    # --------------------------------------------------------------- POST
    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        t0 = time.time()
        try:
            body = self._read_json()
            if path == "/api/state":
                moves = _sanitize_moves(body.get("moves", []))
                return self._send_json(compute_state(moves))
            if path == "/api/engine":
                return self._handle_engine(body)
            if path == "/api/analyze":
                return self._handle_analyze(body)
            return self._send_json({"error": "Unknown endpoint"}, 404)
        except ValueError as e:
            return self._send_json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._send_json({"error": f"Server error: {type(e).__name__}: {e}"}, 500)
        finally:
            if APP and APP.verbose:
                print(f"POST {path} {round((time.time() - t0) * 1000)}ms", flush=True)

    def _handle_engine(self, body: dict):
        if APP is None or APP.engine is None:
            return self._send_json({"error": f"Model not loaded ({APP.load_error if APP else 'no app'})"}, 503)
        moves = _sanitize_moves(body.get("moves", []))
        state = compute_state(moves)
        if state["over"]:
            return self._send_json({"error": "Game is already over"}, 400)
        mode = body.get("mode", "lookahead")
        if mode not in ("lm", "lookahead"):
            mode = "lookahead"
        try:
            temperature = float(body.get("temperature", 0.0 if mode == "lookahead" else 0.6))
            depth = int(body.get("depth", 3))
            width = int(body.get("width", 6))
            tlim_raw = body.get("time_limit_ms")
            time_limit_ms = float(tlim_raw) if tlim_raw is not None else None
        except (TypeError, ValueError):
            raise ValueError("invalid engine parameters")
        temperature = min(max(temperature, 0.0), 2.0)
        depth = min(max(depth, 1), 4)
        width = min(max(width, 1), 16)
        if time_limit_ms is not None:
            time_limit_ms = min(max(time_limit_ms, 100.0), 60000.0)
        seed = body.get("seed")
        if seed is None:
            seed = random.SystemRandom().randrange(1 << 30)
        seed = int(seed) & 0x7FFFFFFF
        kwargs = dict(
            moves_uci=moves, mode=mode, temperature=temperature,
            depth=depth, width=width, seed=seed,
        )
        if time_limit_ms is not None:
            kwargs["time_limit_ms"] = time_limit_ms
        with APP.lock:
            res = APP.engine.choose_move(**kwargs)
        mv = res.pop("move")
        frm, to, promo = mv
        uci = res["uci"]
        after_state = compute_state(moves + [uci])
        res["seed"] = seed
        res["from"] = _sq_name(frm)
        res["to"] = _sq_name(to)
        res["promotion"] = None if promo == 0 else _promo_letter(promo)
        res["state"] = after_state
        return self._send_json({"move": {"uci": uci, "san": res["san"], "from": res["from"], "to": res["to"],
                                         "promotion": res["promotion"]}, "analysis": res})

    def _handle_analyze(self, body: dict):
        if APP is None or APP.engine is None:
            return self._send_json({"error": f"Model not loaded ({APP.load_error if APP else 'no app'})"}, 503)
        moves = _sanitize_moves(body.get("moves", []))
        top = body.get("top", 5)
        try:
            top = min(max(int(top), 1), 10)
        except (TypeError, ValueError):
            top = 5
        with APP.lock:
            info = APP.engine.analyze(moves_uci=moves, top=top)
        return self._send_json(info)


def _sq_name(sq: int) -> str:
    return "abcdefgh"[sq & 7] + str((sq >> 4) + 1)


def _promo_letter(promo: int) -> str:
    return {2: "n", 3: "b", 4: "r", 5: "q"}[promo]


# ==========================================================================
# Entrypoint
# ==========================================================================
def run_server(host: str = "127.0.0.1", port: int = 8000, model: str = "checkpoints/finetune/final.pt",
               threads: int = 4, verbose: bool = False):
    global APP
    APP = App(model, threads=threads, verbose=verbose)
    if APP.engine is not None:
        print(f"Loaded model {model} ({APP.engine.model.num_params():,} params) in {APP.load_seconds}s", flush=True)
    else:
        print(f"WARNING: could not load model '{model}': {APP.load_error}", flush=True)
        print("         The board UI and /api/state still work; engine endpoints will return 503.", flush=True)
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print(f"BoardLens web app running at {url}  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        httpd.server_close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BoardLens local web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "finetune" / "final.pt"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    run_server(args.host, args.port, args.model, args.threads, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Terminal interface for BoardLens.

Commands::

    python -m boardlens.cli analyze --model checkpoints/finetune/final.pt --moves e2e4 e7e5
    python -m boardlens.cli play    --model checkpoints/finetune/final.pt --color white
    python -m boardlens.cli selfplay --model checkpoints/finetune/final.pt --games 2
"""

from __future__ import annotations

import argparse
import sys

from .chess import BLACK, WHITE, Board, START_FEN
from .engine import BoardLensEngine, play_game

GLYPHS = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
}


def _unicode_ok() -> bool:
    enc = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "♞".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def render_board(board: Board, flipped: bool = False) -> str:
    """Compact text board from a :class:`Board`."""
    glyphs = GLYPHS if _unicode_ok() else {k: v.upper() if k.isupper() else v.lower() for k, v in
                                           {"P": "P", "N": "N", "B": "B", "R": "R", "Q": "Q", "K": "K",
                                            "p": "p", "n": "n", "b": "b", "r": "r", "q": "q", "k": "k"}.items()}
    rows = []
    for r in range(7, -1, -1) if not flipped else range(8):
        cells = []
        for f in range(8) if not flipped else range(7, -1, -1):
            pc = board.b[r * 16 + f]
            if pc == 0:
                cells.append(" . ")
            else:
                ch = "PNBRQK"[((pc & 7) - 1)]
                if pc & 8:
                    ch = ch.lower()
                cells.append(f" {glyphs[ch]} ")
        rows.append(f"{r + 1} |" + "|".join(cells) + "|")
    lines = ["    a  b  c  d  e  f  g  h" if not flipped else "    h  g  f  e  d  c  b  a"]
    lines += rows
    return "\n".join(lines)


def _value_text(v: dict) -> str:
    return f"win {v['win'] * 100:4.1f}%  draw {v['draw'] * 100:4.1f}%  loss {v['loss'] * 100:4.1f}%  (expected {v['expected']:.2f})"


def cmd_analyze(args) -> int:
    eng = BoardLensEngine(args.model, threads=args.threads)
    info = eng.analyze(args.moves or None, args.fen, top=args.top)
    board = Board(info["fen"])
    print(render_board(board))
    print(f"\nStatus: {info['status']} | side to move: {info['turn']}")
    print(f"Value head: {_value_text(info['value'])}")
    if info["policy"]:
        print("Policy head (legal-move distribution):")
        for i, p in enumerate(info["policy"], 1):
            print(f"  {i}. {p['san']:<8} {p['prob'] * 100:5.1f}%  ({p['uci']})")
    return 0


def _agent_opts(args) -> dict:
    return {"mode": args.mode, "temperature": args.temperature, "depth": args.depth,
            "width": args.width}


def cmd_play(args) -> int:
    eng = BoardLensEngine(args.model, threads=args.threads)
    board = Board(args.fen or START_FEN)
    history: list[str] = []
    human = WHITE if args.color == "white" else BLACK
    agent = _agent_opts(args)
    flipped = human == BLACK

    def show():
        print()
        print(render_board(board, flipped=flipped))
        print(f"FEN: {board.fen()}")
        status = board.status()
        if status != "ongoing":
            print(f"*** {status} ***")
        else:
            side = "White" if board.turn == WHITE else "Black"
            print(f"{side} to move{' (check)' if board.in_check() else ''}")

    print(f"BoardLens terminal — you are {'White' if human == WHITE else 'Black'}; "
          f"engine: {args.mode}, T={args.temperature}, depth={args.depth}, width={args.width}")
    print("Type SAN or UCI moves, or: undo | hint | eval | quit")
    show()

    while board.status() == "ongoing":
        if board.turn != human:
            res = eng.choose_move(moves_uci=history, mode=args.mode, temperature=args.temperature,
                                  depth=args.depth, width=args.width, seed=args.seed)
            args.seed = (args.seed + 1) & 0x7FFFFFFF
            board.make_move(res["move"])
            history.append(res["uci"])
            depth_txt = ""
            if res.get("depth_reached"):
                depth_txt = (f"depth {res['depth_reached']}/{res['depth']}, "
                             f"{res.get('evals', 0)} evals, ")
            print(f"\nBoardLens plays {res['san']}  ({depth_txt}{res['nodes']} nodes, "
                  f"{res['elapsed_ms']} ms, value {_value_text(res['value'])})")
            if res.get("candidates"):
                for c in res["candidates"]:
                    mark = "*" if c["chosen"] else " "
                    bound = "≤" if c.get("bound") == "upper" else ""
                    pv = " ".join(c.get("pv_san") or c.get("pv") or [])
                    print(f"   {mark} {c['san']:<8} p={c['prob'] * 100:4.1f}%  "
                          f"q={bound}{c['q']:.2f}  {pv}")
            show()
            continue

        try:
            line = input("\nyour move> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        low = line.lower()
        if low in ("quit", "exit", "q"):
            return 0
        if low == "undo":
            if len(history) >= 2:
                history = history[:-2]
                board = Board(args.fen or START_FEN)
                for u in history:
                    board.make_move(board.uci_to_move(u))
                show()
            else:
                print("Nothing to undo.")
            continue
        if low in ("hint", "eval"):
            info = eng.analyze(history, top=5)
            print(f"Value: {_value_text(info['value'])}")
            for p in info["policy"]:
                print(f"   {p['san']:<8} {p['prob'] * 100:5.1f}%")
            continue
        try:
            legal = board.legal_moves()
            mv = None
            if low in [board.move_to_uci(m) for m in legal]:
                mv = next(m for m in legal if board.move_to_uci(m) == low)
            else:
                mv = board.parse_san(line)
                if mv not in legal:
                    raise ValueError("illegal move")
            san = board.san(mv)
            uci = board.move_to_uci(mv)
        except Exception as e:  # noqa: BLE001
            print(f"  ? {e}")
            continue
        board.make_move(mv)
        history.append(uci)
        print(f"  you played {san}")
        show()
    return 0


def cmd_selfplay(args) -> int:
    eng = BoardLensEngine(args.model, threads=args.threads)
    opts = _agent_opts(args)
    for g in range(args.games):
        out = play_game(eng, eng, dict(opts), dict(opts), max_plies=args.max_plies, seed=args.seed + g)
        print(f"\nGame {g + 1}: {out['result']} ({out['status']}) in {len(out['moves'])} plies")
        print(" ".join(out["sans"]))
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(prog="boardlens", description="BoardLens terminal tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="checkpoint .pt file")
    common.add_argument("--threads", type=int, default=4)
    common.add_argument("--mode", choices=["lm", "lookahead"], default="lookahead")
    common.add_argument("--temperature", type=float, default=0.0)
    common.add_argument("--depth", type=int, default=3)
    common.add_argument("--width", type=int, default=6)
    common.add_argument("--seed", type=int, default=1)

    p_an = sub.add_parser("analyze", parents=[common], help="analyse a position")
    p_an.add_argument("--moves", nargs="*", default=[], help="UCI moves from the start position")
    p_an.add_argument("--fen", default=None)
    p_an.add_argument("--top", type=int, default=5)
    p_an.set_defaults(func=cmd_analyze)

    p_pl = sub.add_parser("play", parents=[common], help="play a game in the terminal")
    p_pl.add_argument("--color", choices=["white", "black"], default="white")
    p_pl.add_argument("--fen", default=None)
    p_pl.set_defaults(func=cmd_play)

    p_sp = sub.add_parser("selfplay", parents=[common], help="engine vs engine games")
    p_sp.add_argument("--games", type=int, default=1)
    p_sp.add_argument("--max-plies", type=int, default=120)
    p_sp.set_defaults(func=cmd_selfplay)

    args = ap.parse_args(argv)
    if args.mode == "lm" and args.temperature == 0.0 and args.cmd == "play":
        args.temperature = 0.6
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

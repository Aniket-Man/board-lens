"""Real-game ingestion: PGN -> tokenised, legal-move-labelled datasets.

Pipeline
--------
1. Read every ``*.pgn`` file under ``data/raw/pgn`` (downloaded by
   ``scripts/fetch_data.py`` from PGN Mentor / Lichess).
2. Parse tags + movetext, strip comments / variations / NAGs.
3. Replay each game with our own rules engine, validating every move.
4. Deduplicate games (the same Carlsen-Caruana game may live in both
   players' collections) and split into two disjoint pools:

   * ``pretrain`` (broad pool)  — every game below the elite rating cutoff
     (or without ratings): a wide mix of eras, openings and strength.
   * ``finetune`` (elite pool)  — games where *both* players are rated at
     least ``--elite-elo`` (default 2500): modern super-GM chess.

5. For every position store:
   - the played move token, its index in the legal-move list, the game
     outcome from the side-to-move's perspective,
   - the full list of legal move tokens,
   - a 34-byte packed snapshot of the board ("board lens" tokens),
   - per-game offsets, results, train/val split and metadata.

Everything is written as ``.npy`` files plus ``meta.json`` under
``data/processed/<name>/``.  Replaying is CPU heavy, so chunks of games are
processed in parallel worker processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import re
import sys
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .chess import BLACK, START_FEN, WHITE, Board
from .tokenizer import (
    VOCAB_SIZE, describe_vocab, move_to_id, pack_position, PACKED_POSITION_BYTES,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ROOT / "data" / "raw" / "pgn"
DEFAULT_OUT = ROOT / "data" / "processed"

_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]\s*$')
_MOVE_NUM_RE = re.compile(r"^\d+\.+")
RESULT_TOKENS = ("1-0", "0-1", "1/2-1/2", "*")


# ==========================================================================
# PGN parsing
# ==========================================================================
def iter_pgn_games(text: str):
    """Yield ``(tags, movetext)`` for each game in a PGN document."""
    tags: dict[str, str] = {}
    move_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            if move_lines:
                yield tags, " ".join(move_lines)
                tags, move_lines = {}, []
            continue
        if line.startswith("["):
            if move_lines:
                yield tags, " ".join(move_lines)
                tags, move_lines = {}, []
            m = _TAG_RE.match(line)
            if m:
                tags[m.group(1)] = m.group(2)
            continue
        if line.startswith(";"):
            continue
        # strip trailing ";" comments
        if ";" in line:
            line = line.split(";", 1)[0].strip()
        if line:
            move_lines.append(line)
    if move_lines:
        yield tags, " ".join(move_lines)


def strip_movetext(text: str) -> str:
    """Remove ``{comments}`` and (possibly nested) ``(variations)``."""
    out = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "{":
            j = text.find("}", i + 1)
            i = n if j < 0 else j + 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def movetext_to_sans(text: str) -> tuple[list[str], str]:
    """Return ``(san_moves, result)`` from raw movetext."""
    s = strip_movetext(text)
    sans: list[str] = []
    result = "*"
    for tok in s.split():
        if tok in RESULT_TOKENS:
            result = tok
            break
        tok = _MOVE_NUM_RE.sub("", tok)
        if not tok or tok.startswith("$") or tok.startswith("e.p") or tok == "ep":
            continue
        if tok.startswith("="):        # stray promotion annotation
            continue
        tok = tok.rstrip("!?")
        if not tok:
            continue
        sans.append(tok)
    return sans, result


def _to_int(v: str | None, default: int = 0) -> int:
    if not v:
        return default
    m = re.search(r"\d+", v)
    return int(m.group()) if m else default


def _year(date_tag: str) -> int:
    m = re.match(r"(\d{4})", date_tag or "")
    return int(m.group(1)) if m else 0


def load_games_from_pgn(path: Path) -> list[dict]:
    """Parse one PGN file into lightweight game records."""
    text = path.read_text(encoding="utf-8", errors="replace")
    records = []
    for tags, movetext in iter_pgn_games(text):
        result = (tags.get("Result") or "").strip()
        if result not in ("1-0", "0-1", "1/2-1/2"):
            sans, mt_result = movetext_to_sans(movetext)
            if mt_result in ("1-0", "0-1", "1/2-1/2"):
                result = mt_result
            else:
                continue
        else:
            sans, _ = movetext_to_sans(movetext)
        if not sans:
            continue
        # Only standard chess from the initial position.
        if tags.get("SetUp") == "1" or tags.get("FEN") or tags.get("Variant"):
            variant = (tags.get("Variant") or "").lower()
            if tags.get("FEN") or (variant and variant not in ("standard", "normal", "chess")):
                continue
        records.append({
            "event": tags.get("Event", ""),
            "site": tags.get("Site", ""),
            "date": tags.get("Date", ""),
            "year": _year(tags.get("Date", "")),
            "white": tags.get("White", ""),
            "black": tags.get("Black", ""),
            "result": result,
            "white_elo": _to_int(tags.get("WhiteElo")),
            "black_elo": _to_int(tags.get("BlackElo")),
            "sans": sans,
            "source": path.name,
        })
    return records


def scan_sources(sources: Path | list[Path], elite_elo: int, verbose: bool = True) -> dict:
    """Read all PGN files, dedupe, validate SAN cheaply, classify pools.

    Returns ``{"broad": [...], "elite": [...], stats: {...}}``.
    """
    if isinstance(sources, Path):
        files = sorted(sources.glob("*.pgn"))
    else:
        files = sorted(Path(p) for p in sources)
    seen: set[bytes] = set()
    pools: dict[str, list[dict]] = {"broad": [], "elite": []}
    stats = {
        "files": [f.name for f in files],
        "games_in_files": 0, "duplicates": 0, "without_result": 0,
        "kept": 0, "elite_threshold": elite_elo,
    }
    for fi, path in enumerate(files):
        recs = load_games_from_pgn(path)
        stats["games_in_files"] += len(recs)
        kept_here = 0
        for g in recs:
            fp = hashlib.blake2b(
                f"{g['white'].lower()}|{g['black'].lower()}|{g['date']}|{g['result']}|{' '.join(g['sans'])}".encode(),
                digest_size=16,
            ).digest()
            if fp in seen:
                stats["duplicates"] += 1
                continue
            seen.add(fp)
            is_elite = g["white_elo"] >= elite_elo and g["black_elo"] >= elite_elo
            pools["elite" if is_elite else "broad"].append(g)
            kept_here += 1
        stats["kept"] += kept_here
        if verbose and (fi % 8 == 0 or fi == len(files) - 1):
            print(
                f"  [{fi + 1}/{len(files)}] {path.name:<26} games={len(recs):>6} kept={kept_here:>6} "
                f"| total broad={len(pools['broad'])} elite={len(pools['elite'])} dup={stats['duplicates']}",
                flush=True,
            )
    return {"pools": pools, "stats": stats}


# ==========================================================================
# Parallel replay workers
# ==========================================================================
def _replay_chunk(task: tuple[list[dict], int, int]) -> dict:
    """Replay a chunk of games, returning packed numpy arrays.

    task = (games, min_plies, max_plies)
    """
    games, min_plies, max_plies = task
    played = array("H")
    target_idx = array("B")
    value_target = array("B")
    legal_offsets = array("I", [0])
    legal_ids = array("H")
    packed = bytearray()
    game_offsets = array("I", [0])
    results = array("B")
    splits = array("B")
    meta = array("H")       # [white_elo, black_elo, year, plies] per game
    failures: list[str] = []
    n_fail = 0

    for g in games:
        sans = g["sans"]
        result = g["result"]
        res_white = 1.0 if result == "1-0" else 0.0 if result == "0-1" else 0.5
        board = Board(START_FEN)
        start_played = len(played)
        start_off = len(legal_offsets) - 1
        start_legal = len(legal_ids)
        start_packed = len(packed)
        ok = True
        plies = 0
        for san in sans[:max_plies]:
            legal = board.legal_moves()
            if not legal:
                ok = False
                break
            try:
                mv = board.parse_san(san, legal=legal)
                ti = legal.index(mv)
            except Exception as e:  # noqa: BLE001
                ok = False
                if len(failures) < 5:
                    failures.append(f"{g['white']} - {g['black']} {g['date']}: {e!r} at ply {plies}")
                break
            ids = [move_to_id(m) for m in legal]
            played.append(ids[ti])
            target_idx.append(ti)
            legal_ids.extend(ids)
            legal_offsets.append(len(legal_ids))
            packed.extend(pack_position(board))
            side_score = res_white if board.turn == WHITE else 1.0 - res_white
            value_target.append(2 if side_score == 1.0 else 1 if side_score == 0.5 else 0)
            board.make_move(mv)
            plies += 1

        if not ok or (plies - 0) < min_plies or plies == 0:
            # roll back partial game
            del played[start_played:]
            del target_idx[start_played:]
            del value_target[start_played:]
            del legal_offsets[start_off + 1:]
            del legal_ids[start_legal:]
            del packed[start_packed * PACKED_POSITION_BYTES:]
            if not ok:
                n_fail += 1
            continue

        results.append(2 if result == "1-0" else 0 if result == "0-1" else 1)
        splits.append(int(g.get("split", 0)))
        game_offsets.append(len(played))
        meta.extend([min(g["white_elo"], 65535), min(g["black_elo"], 65535), min(g["year"], 65535), plies])

    return {
        "played": played,
        "target_idx": target_idx,
        "value_target": value_target,
        "legal_offsets": legal_offsets,
        "legal_ids": legal_ids,
        "packed": packed,
        "game_offsets": game_offsets,
        "results": results,
        "splits": splits,
        "meta": meta,
        "n_fail": n_fail,
        "failures": failures,
    }


def _as_array(seq, dtype) -> np.ndarray:
    return np.frombuffer(seq, dtype=dtype).copy() if not isinstance(seq, (bytes, bytearray)) \
        else np.frombuffer(seq, dtype=dtype).copy()


def build_pool(name: str, games: list[dict], out_dir: Path, workers: int,
               min_plies: int = 4, max_plies: int = 400, val_every: int = 40,
               chunk_size: int = 150, seed: int = 1234, pool_stats: dict | None = None) -> dict:
    """Replay all games of a pool and write the dataset files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    games = list(games)
    rng.shuffle(games)
    for i, g in enumerate(games):
        g["split"] = 1 if (val_every and i % val_every == val_every - 1) else 0

    played = array("H")
    target_idx = array("B")
    value_target = array("B")
    legal_offsets = array("I", [0])
    legal_ids = array("H")
    packed = bytearray()
    game_offsets = array("I", [0])
    results = array("B")
    splits = array("B")
    meta = array("H")
    n_fail_total = 0
    fail_samples: list[str] = []
    n_games = len(games)
    n_done = 0
    t0 = time.time()

    chunks = [(games[i:i + chunk_size], min_plies, max_plies) for i in range(0, n_games, chunk_size)]
    if workers <= 1:
        results_iter = map(_replay_chunk, chunks)
        pool = None
    else:
        pool = mp.Pool(processes=workers)
        results_iter = pool.imap_unordered(_replay_chunk, chunks)

    try:
        for res in results_iter:
            base = len(played)
            legal_base = len(legal_ids)
            played.frombytes(_as_array(res["played"], np.uint16).tobytes())
            target_idx.frombytes(_as_array(res["target_idx"], np.uint8).tobytes())
            value_target.frombytes(_as_array(res["value_target"], np.uint8).tobytes())
            legal_ids.frombytes(_as_array(res["legal_ids"], np.uint16).tobytes())
            packed.extend(res["packed"])
            lo = _as_array(res["legal_offsets"], np.uint32)[1:].astype(np.uint64) + legal_base
            legal_offsets.frombytes(lo.astype(np.uint32).tobytes())
            go = _as_array(res["game_offsets"], np.uint32)[1:].astype(np.uint64) + base
            game_offsets.frombytes(go.astype(np.uint32).tobytes())
            results.frombytes(_as_array(res["results"], np.uint8).tobytes())
            splits.frombytes(_as_array(res["splits"], np.uint8).tobytes())
            meta.frombytes(_as_array(res["meta"], np.uint16).tobytes())
            n_fail_total += res["n_fail"]
            fail_samples.extend(res["failures"][: max(0, 10 - len(fail_samples))])
            # games count in chunk (all games attempted)
            # progress is measured in chunks finished
            n_done += 1
            if n_done % max(1, len(chunks) // 10) == 0 or n_done == len(chunks):
                dt = time.time() - t0
                print(f"  [{name}] {n_done}/{len(chunks)} chunks | {len(played):,} positions | "
                      f"{(len(played) / max(dt, 1e-6)):.0f} pos/s | failed games {n_fail_total}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # ---- write files ----
    def save(fname: str, arr: np.ndarray):
        np.save(out_dir / fname, arr)

    played_arr = _as_array(played, np.uint16)
    target_arr = _as_array(target_idx, np.uint8)
    legal_offsets_arr = _as_array(legal_offsets, np.uint32)
    legal_ids_arr = _as_array(legal_ids, np.uint16)
    # Fail loudly if chunk merging ever misaligns the ragged legal-move lists.
    legal_lens = np.diff(legal_offsets_arr.astype(np.int64))
    if len(legal_lens) != len(played_arr):
        raise ValueError(f"legal_offsets has {len(legal_lens)} entries for {len(played_arr)} positions")
    if (legal_lens <= 0).any():
        raise ValueError("corrupt dataset: some positions have zero legal moves")
    if (target_arr >= legal_lens).any():
        raise ValueError("corrupt dataset: target_idx out of range of its legal moves")
    save("played.npy", played_arr)
    save("target_idx.npy", target_arr)
    save("value_target.npy", _as_array(value_target, np.uint8))
    save("legal_offsets.npy", legal_offsets_arr)
    save("legal_ids.npy", legal_ids_arr)
    save("positions_packed.npy", np.frombuffer(bytes(packed), dtype=np.uint8).reshape(-1, PACKED_POSITION_BYTES))
    game_offsets_arr = _as_array(game_offsets, np.uint32)
    save("game_offsets.npy", game_offsets_arr)
    results_arr = _as_array(results, np.uint8)
    save("game_results.npy", results_arr)
    splits_arr = _as_array(splits, np.uint8)
    save("game_splits.npy", splits_arr)
    meta_arr = _as_array(meta, np.uint16).reshape(-1, 4)
    save("game_meta.npy", meta_arr)

    n_games_ok = len(results_arr)
    n_pos = int(len(played_arr))
    n_legal = int(len(legal_ids_arr))
    plies = np.diff(game_offsets_arr.astype(np.int64))
    minute = np.diff(legal_offsets_arr.astype(np.int64))
    summary = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "vocab": describe_vocab(),
        "vocab_size": VOCAB_SIZE,
        "games_attempted": n_games,
        "games_ok": n_games_ok,
        "games_failed": n_fail_total + max(0, n_games - n_games_ok - n_fail_total),
        "games_below_min_plies": max(0, n_games - n_games_ok - n_fail_total),
        "positions": n_pos,
        "legal_moves_total": n_legal,
        "avg_plies_per_game": float(plies.mean()) if n_games_ok else 0.0,
        "max_plies": int(plies.max()) if n_games_ok else 0,
        "avg_legal_moves": float(minute.mean()) if n_pos else 0.0,
        "train_games": int((splits_arr == 0).sum()),
        "val_games": int((splits_arr == 1).sum()),
        "train_positions": int(np.sum(plies[splits_arr == 0])) if n_games_ok else 0,
        "val_positions": int(np.sum(plies[splits_arr == 1])) if n_games_ok else 0,
        "results": {
            "white_win": float((results_arr == 2).mean()) if n_games_ok else 0.0,
            "draw": float((results_arr == 1).mean()) if n_games_ok else 0.0,
            "black_win": float((results_arr == 0).mean()) if n_games_ok else 0.0,
        },
        "median_min_elo": float(np.median(meta_arr[:, :2].min(axis=1))) if n_games_ok else 0.0,
        "mean_year": float(meta_arr[:, 2].mean()) if n_games_ok else 0.0,
        "year_range": [int(meta_arr[:, 2].min()), int(meta_arr[:, 2].max())] if n_games_ok else [0, 0],
        "val_every": val_every,
        "min_plies": min_plies,
        "max_plies": max_plies,
        "seed": seed,
        "pool_stats": pool_stats or {},
        "replay_failures_sample": fail_samples,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [{name}] wrote {n_games_ok:,} games / {n_pos:,} positions to {out_dir}", flush=True)
    return summary


# ==========================================================================
# Dataset reader used by training & evaluation
# ==========================================================================
class ChessDataset:
    """Memory-mapped access to a processed dataset."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        self.played = np.load(self.path / "played.npy", mmap_mode="r")
        self.target_idx = np.load(self.path / "target_idx.npy", mmap_mode="r")
        self.value_target = np.load(self.path / "value_target.npy", mmap_mode="r")
        self.legal_offsets = np.load(self.path / "legal_offsets.npy", mmap_mode="r")
        self.legal_ids = np.load(self.path / "legal_ids.npy", mmap_mode="r")
        self.packed = np.load(self.path / "positions_packed.npy", mmap_mode="r")
        self.game_offsets = np.load(self.path / "game_offsets.npy", mmap_mode="r").astype(np.int64)
        self.game_results = np.load(self.path / "game_results.npy", mmap_mode="r")
        self.game_splits = np.load(self.path / "game_splits.npy", mmap_mode="r")
        self.game_meta = np.load(self.path / "game_meta.npy", mmap_mode="r")

        self.n_games = len(self.game_offsets) - 1
        self.n_positions = int(self.game_offsets[-1])

        # Integrity check: ragged legal-move offsets must line up with positions,
        # and every played move must be a valid index into its legal-move list.
        if int(self.legal_offsets[0]) != 0 or int(self.legal_offsets[-1]) != len(self.legal_ids):
            raise ValueError(f"corrupt dataset in {self.path}: legal_offsets do not match legal_ids")
        legal_lens = np.diff(np.asarray(self.legal_offsets, dtype=np.int64))
        if len(legal_lens) != self.n_positions or (legal_lens <= 0).any():
            raise ValueError(f"corrupt dataset in {self.path}: invalid legal-move list lengths")
        if (np.asarray(self.target_idx) >= legal_lens).any():
            raise ValueError(f"corrupt dataset in {self.path}: target_idx out of range")
        self.game_plies = np.diff(self.game_offsets)
        self.game_starts = self.game_offsets[:-1]

        # Position pools for train / val (positions are grouped by game).
        self.pos_pools: dict[int, np.ndarray] = {}
        for split in (0, 1):
            g_idx = np.nonzero(self.game_splits == split)[0]
            if len(g_idx) == 0:
                self.pos_pools[split] = np.zeros(0, dtype=np.int64)
                continue
            # positions are contiguous per game, and game order is preserved
            ranges = [np.arange(self.game_offsets[g], self.game_offsets[g + 1], dtype=np.int64) for g in g_idx]
            self.pos_pools[split] = np.concatenate(ranges) if ranges else np.zeros(0, dtype=np.int64)

    # -- batching ----------------------------------------------------------
    def make_batch(self, positions: np.ndarray, block_size: int = 132):
        """Build a training batch for global position indices.

        Sequence layout: [67 board tokens][BOS][history tokens...][PAD...].
        Returns a dict of numpy arrays; ``last_idx`` marks the final real token.
        """
        from .tokenizer import unpack_position_codes, codes_to_tokens, BOS_ID, PAD_ID

        positions = np.asarray(positions, dtype=np.int64)
        B = len(positions)
        H = block_size - 68          # number of history moves that fit
        if H < 0:
            raise ValueError("block_size too small")
        T = block_size

        # locate game for each position
        game = np.searchsorted(self.game_offsets, positions, side="right") - 1
        g_start = self.game_offsets[game]
        packed = np.asarray(self.packed[positions], dtype=np.uint8)
        board_tokens = codes_to_tokens(unpack_position_codes(packed))   # [B, 67]

        input_ids = np.zeros((B, T), dtype=np.int64)
        input_ids[:, :67] = board_tokens
        input_ids[:, 67] = BOS_ID
        last_idx = np.empty(B, dtype=np.int64)
        played_all = self.played          # global move tokens (memmap)

        for i in range(B):
            start = int(g_start[i])
            end = int(positions[i])
            lo = max(start, end - H)
            n = end - lo
            if n:
                input_ids[i, 68:68 + n] = played_all[lo:end]
            last_idx[i] = 67 + n

        # legal move lists (ragged -> padded)
        offs = np.asarray(self.legal_offsets[positions], dtype=np.int64)
        ends = np.asarray(self.legal_offsets[positions + 1], dtype=np.int64)
        lens = ends - offs
        Lmax = int(lens.max())
        legal = np.zeros((B, Lmax), dtype=np.int64)
        legal_mask = np.zeros((B, Lmax), dtype=bool)
        legal_ids = np.asarray(self.legal_ids)
        for i in range(B):
            n = int(lens[i])
            legal[i, :n] = legal_ids[offs[i]:ends[i]]
            legal_mask[i, :n] = True

        return {
            "input_ids": input_ids,
            "last_idx": last_idx,
            "legal_ids": legal,
            "legal_mask": legal_mask,
            "target_idx": np.asarray(self.target_idx[positions], dtype=np.int64),
            "value_target": np.asarray(self.value_target[positions], dtype=np.int64),
        }


def load_dataset(path: Path | str) -> ChessDataset:
    return ChessDataset(path)


# ==========================================================================
# CLI
# ==========================================================================
def cmd_build(args) -> int:
    t0 = time.time()
    print(f"Scanning PGN sources under {args.sources} ...", flush=True)
    scan = scan_sources(Path(args.sources), args.elite_elo)
    stats = scan["stats"]
    print(f"Kept {stats['kept']:,} unique games (duplicates removed: {stats['duplicates']:,}). "
          f"broad={len(scan['pools']['broad']):,} elite={len(scan['pools']['elite']):,}", flush=True)

    out_root = Path(args.out)
    plans = []
    if "broad" in args.pools:
        games = scan["pools"]["broad"]
        if args.max_broad and len(games) > args.max_broad:
            games = random.Random(args.seed).sample(games, args.max_broad)
        plans.append(("pretrain", games))
    if "elite" in args.pools:
        games = scan["pools"]["elite"]
        if args.max_elite and len(games) > args.max_elite:
            games = random.Random(args.seed + 1).sample(games, args.max_elite)
        plans.append(("finetune", games))

    summaries = []
    for name, games in plans:
        if not games:
            print(f"[{name}] no games - skipped")
            continue
        print(f"Building '{name}' from {len(games):,} games with {args.workers} workers ...", flush=True)
        summ = build_pool(
            name, games, out_root / name, workers=args.workers,
            min_plies=args.min_plies, max_plies=args.max_plies, val_every=args.val_every,
            chunk_size=args.chunk_size, seed=args.seed, pool_stats=stats,
        )
        summaries.append(summ)
    print(f"All done in {time.time() - t0:.1f}s", flush=True)
    return 0


def cmd_stats(args) -> int:
    for path in args.paths:
        meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
        keys = ["name", "games_ok", "games_failed", "positions", "train_positions", "val_positions",
                "avg_plies_per_game", "avg_legal_moves", "results", "median_min_elo", "mean_year",
                "year_range", "seconds"]
        print(f"== {path} ==")
        for k in keys:
            print(f"  {k}: {meta.get(k)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BoardLens real-game data pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build pretrain/finetune datasets from PGN files")
    b.add_argument("--sources", default=str(DEFAULT_SOURCES))
    b.add_argument("--out", default=str(DEFAULT_OUT))
    b.add_argument("--pools", default="broad,elite", help="comma list: broad,elite")
    b.add_argument("--elite-elo", type=int, default=2500, help="both players >= this => elite pool")
    b.add_argument("--max-broad", type=int, default=0, help="cap on broad games (0 = all)")
    b.add_argument("--max-elite", type=int, default=0, help="cap on elite games (0 = all)")
    b.add_argument("--min-plies", type=int, default=4)
    b.add_argument("--max-plies", type=int, default=400)
    b.add_argument("--val-every", type=int, default=40)
    b.add_argument("--chunk-size", type=int, default=150)
    b.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2)))
    b.add_argument("--seed", type=int, default=1234)
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("stats", help="print dataset summaries")
    s.add_argument("paths", nargs="+")
    s.set_defaults(func=cmd_stats)

    args = ap.parse_args(argv)
    args.pools = [p.strip() for p in args.pools.split(",") if p.strip()]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

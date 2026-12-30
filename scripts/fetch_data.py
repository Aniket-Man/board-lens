"""Download real chess games for BoardLens.

Sources
-------
1. PGN Mentor player collections (https://www.pgnmentor.com/files.html) —
   large archives of real tournament games for 50+ elite players, spanning
   Morphy to Firouzja.  Files are small (~0.5–2.4 MB zip) and the host is fast.
2. Lichess open broadcast database (https://database.lichess.org/#broadcasts)
   — real elite tournament games played on Lichess (optional, small).

Usage::

    python -m scripts.fetch_data                 # PGN Mentor collections
    python -m scripts.fetch_data --broadcasts    # also Lichess broadcast months
    python -m scripts.fetch_data --list          # show what would be fetched

The zips are cached in ``data/raw/zips`` and extracted to ``data/raw/pgn``.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ZIPS = RAW / "zips"
PGN = RAW / "pgn"

# Player collections chosen for breadth (openings/eras) + deep modern elite
# coverage.  Each zip contains one .pgn with thousands of real games.
PLAYERS = [
    # modern elite (great for the fine-tuning stage)
    "Carlsen", "Caruana", "Nakamura", "Firouzja", "Nepomniachtchi", "Ding",
    "Gukesh", "Erigaisi", "Abdusattorov", "Praggnanandhaa", "Giri", "So",
    "Aronian", "VachierLagrave", "Mamedyarov", "Duda", "Rapport", "Keymer",
    "Sindarov", "Andreikin", "Grischuk", "Svidler", "Karjakin", "Navara",
    "Adams", "Jobava", "Bacrot",
    # strong 2000s–2010s
    "Anand", "Kramnik", "Karpov", "Kamsky", "Shirov", "Ivanchuk", "Gelfand",
    "Korchnoi", "Dreev", "VanWely", "Timman", "Kosteniuk",
    # classics / historical
    "Kasparov", "Fischer", "Tal", "Petrosian", "Spassky", "Keres", "Smyslov",
    "Bronstein", "Botvinnik", "Capablanca", "Alekhine", "Lasker", "Morphy",
]

BROADCAST_MONTHS = ["2025-11", "2025-10", "2025-09", "2025-08"]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def fetch(url: str, dest: Path, retries: int = 4) -> Path:
    """Download ``url`` to ``dest`` (skips if already complete)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BoardLens/1.0 (data fetch)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                tmp = dest.with_suffix(dest.suffix + ".part")
                got = 0
                t0 = time.time()
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                if total and got != total:
                    raise IOError(f"incomplete download ({got}/{total} bytes)")
                tmp.replace(dest)
                dt = max(time.time() - t0, 1e-6)
                print(f"  ok  {dest.name:<28} {human(got):>8}  ({human(got / dt)}/s)", flush=True)
                return dest
        except Exception as e:  # noqa: BLE001 - network errors vary
            if dest.exists() and dest.stat().st_size > 0 and attempt == 1:
                return dest
            print(f"  ..  {url} attempt {attempt}/{retries}: {e}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}")


def fetch_player(name: str) -> str:
    dest = ZIPS / f"{name}.zip"
    if not dest.exists():
        fetch(f"https://www.pgnmentor.com/players/{name}.zip", dest)
    out = PGN / f"{name}.pgn"
    if not out.exists():
        try:
            with zipfile.ZipFile(dest) as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(".pgn")]
                if not members:
                    raise RuntimeError("no pgn in zip")
                data = zf.read(members[0])
            out.write_bytes(data)
            return f"{name}: {human(len(data))} pgn"
        except Exception as e:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            return f"{name}: FAILED ({e})"
    return f"{name}: cached"


def fetch_broadcast(month: str) -> str:
    try:
        import zstandard  # type: ignore
    except ImportError:
        return f"broadcast {month}: skipped (pip install zstandard)"
    dest = RAW / "broadcast" / f"lichess_db_broadcast_{month}.pgn.zst"
    out = PGN / f"broadcast_{month}.pgn"
    if not out.exists():
        fetch(f"https://database.lichess.org/broadcast/lichess_db_broadcast_{month}.pgn.zst", dest)
        with open(dest, "rb") as fh, open(out, "wb") as fo:
            zstandard.ZstdDecompressor().copy_stream(fh, fo)
    return f"broadcast {month}: {human(out.stat().st_size)} pgn"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--broadcasts", action="store_true", help="also fetch Lichess broadcast months")
    ap.add_argument("--list", action="store_true", help="list sources and exit")
    args = ap.parse_args()

    if args.list:
        print(f"{len(PLAYERS)} PGN Mentor player collections:")
        print("  " + ", ".join(PLAYERS))
        if args.broadcasts:
            print("Lichess broadcast months: " + ", ".join(BROADCAST_MONTHS))
        return 0

    ZIPS.mkdir(parents=True, exist_ok=True)
    PGN.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {len(PLAYERS)} PGN Mentor player collections into {PGN} ...", flush=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_player, p) for p in PLAYERS]
        for fut in as_completed(futs):
            try:
                msg = fut.result()
                if "FAILED" in msg:
                    failures += 1
                print(msg, flush=True)
            except Exception as e:  # noqa: BLE001
                failures += 1
                print("FAILED:", e, flush=True)

    if args.broadcasts:
        for month in BROADCAST_MONTHS:
            try:
                print(fetch_broadcast(month), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"broadcast {month}: FAILED ({e})", flush=True)

    total = sum(p.stat().st_size for p in PGN.glob("*.pgn"))
    print(f"Done. {len(list(PGN.glob('*.pgn')))} PGN files, {human(total)} of real games. Failures: {failures}")
    return 1 if failures and failures == len(PLAYERS) else 0


if __name__ == "__main__":
    sys.exit(main())

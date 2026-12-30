"""Render training curves from BoardLens ``train_log.jsonl`` files to SVG.

Usage::

    python scripts/plot_training.py --out reports/training_curves.svg \
        checkpoints/pretrain checkpoints/finetune

Pure standard library — no matplotlib needed on the training runner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PALETTE = {
    "pretrain": {"main": "#4fd1c5", "soft": "#2b8f87", "label": "Pre-training (broad pool)"},
    "finetune": {"main": "#eab354", "soft": "#a37a35", "label": "Fine-tuning (elite 2500+ pool)"},
}
BG = "#12161f"
PANEL = "#171c27"
GRID = "#273044"
TEXT = "#e9ecf2"
MUTED = "#8b94a7"


def load_log(run_dir: Path) -> dict:
    log = run_dir / "train_log.jsonl"
    out = {"train": [], "val": [], "name": run_dir.name}
    if not log.exists():
        # also look next to the run dir (artifacts downloaded flat)
        alt = run_dir / "train_log.jsonl"
        if not alt.exists():
            return out
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if rec.get("type") == "train":
            out["train"].append(rec)
        elif rec.get("type") == "val":
            out["val"].append(rec)
    return out


def nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw = span / n
    mag = 10 ** __import__("math").floor(__import__("math").log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    else:
        step = 10 * mag
    start = (lo // step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.51:
        ticks.append(round(v, 6))
        v += step
    return ticks


def make_chart(series: list[tuple[str, dict]], out_path: Path) -> None:
    W, H = 1000, 480
    pad_l, pad_r, pad_t, pad_b = 62, 26, 92, 72
    gap = 40
    pw = (W - pad_l - pad_r - gap) / 2
    ph = H - pad_t - pad_b
    x0a = pad_l
    x0b = pad_l + pw + gap

    # collect ranges
    max_step = 1
    loss_vals: list[float] = []
    acc_vals: list[float] = []
    for name, d in series:
        for r in d["train"]:
            max_step = max(max_step, int(r.get("step", 0)))
            loss_vals.append(float(r.get("policy_loss", 0.0)))
            acc_vals.append(float(r.get("acc", 0.0)))
        for r in d["val"]:
            max_step = max(max_step, int(r.get("step", 0)))
            loss_vals.append(float(r.get("policy_loss", r.get("loss", 0.0))))
            acc_vals.append(max(float(r.get("acc", 0.0)), float(r.get("top3", 0.0)), float(r.get("value_acc", 0.0))))

    def sx(step: float, x0: float) -> float:
        return x0 + (float(step) / max_step) * pw

    def sy_loss(v: float, lo_l: float, hi_l: float, y0: float) -> float:
        return y0 + ph - ((v - lo_l) / max(hi_l - lo_l, 1e-9)) * ph

    def sy_acc(v: float, hi_a: float, y0: float) -> float:
        return y0 + ph - (v / max(hi_a, 1e-9)) * ph

    if loss_vals:
        lo_l = min(loss_vals)
        lo_l = max(0.0, lo_l - (max(loss_vals) - lo_l) * 0.08 - 0.02)
        hi_l = max(loss_vals) * 1.04
    else:
        lo_l, hi_l = 0.0, 1.0
    if acc_vals:
        hi_a = min(1.0, max(acc_vals) * 1.15 + 0.02)
        lo_a = 0.0
    else:
        hi_a, lo_a = 1.0, 0.0

    y0 = pad_t
    parts: list[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">')
    parts.append(f'<rect width="{W}" height="{H}" rx="18" fill="{BG}"/>')
    parts.append(f'<text x="{pad_l}" y="32" fill="{TEXT}" font-size="19" font-weight="700">BoardLens LM · training curves</text>')
    parts.append(f'<text x="{W - pad_r}" y="32" fill="{MUTED}" font-size="12" text-anchor="end">1.24M-parameter GPT · trained on real tournament games</text>')

    # legend
    lx = pad_l
    for name, _ in series:
        if name not in PALETTE:
            continue
        col = PALETTE[name]
        parts.append(f'<circle cx="{lx + 5}" cy="58" r="4.5" fill="{col["main"]}"/>')
        parts.append(f'<text x="{lx + 15}" y="62" fill="{MUTED}" font-size="12">{col["label"]}</text>')
        lx += 215

    def polyline(pts: list[tuple], x0: float, yfn, color: str, width: float, dash: str = "", opacity: float = 1.0) -> None:
        if len(pts) < 1:
            return
        p = " ".join(f"{sx(s, x0):.1f},{yfn(float(v)):.1f}" for s, v in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" '
                     f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}"{dash_attr}/>')

    # panels
    for (title, x0, ticks, kind) in (
        ("Legal-move cross-entropy loss", x0a, nice_ticks(lo_l, hi_l), "loss"),
        ("Accuracy — train top-1 · val top-1 / top-3 / value", x0b, nice_ticks(lo_a, hi_a), "acc"),
    ):
        parts.append(f'<rect x="{x0:.1f}" y="{y0}" width="{pw:.1f}" height="{ph}" rx="10" fill="{PANEL}"/>')
        parts.append(f'<text x="{x0 + 12:.1f}" y="{y0 - 10}" fill="{TEXT}" font-size="12.5" font-weight="600">{title}</text>')
        for t in ticks:
            if kind == "loss":
                if t < lo_l - 1e-9 or t > hi_l + 1e-9:
                    continue
                y = sy_loss(t, lo_l, hi_l, y0)
                lab = f"{t:.2f}"
            else:
                if t < 0 or t > hi_a + 1e-9:
                    continue
                y = sy_acc(t, hi_a, y0)
                lab = f"{t * 100:.0f}%"
            parts.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + pw:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 8:.1f}" y="{y + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{lab}</text>')
        # x ticks
        for frac in (0, 0.25, 0.5, 0.75, 1.0):
            st = int(round(max_step * frac))
            x = x0 + frac * pw
            parts.append(f'<line x1="{x:.1f}" y1="{y0 + ph:.1f}" x2="{x:.1f}" y2="{y0 + ph + 4:.1f}" stroke="{GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x:.1f}" y="{y0 + ph + 18:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="middle">{st}</text>')
        parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 37:.1f}" fill="{MUTED}" font-size="11" text-anchor="middle">optimizer step</text>')

        for name, d in series:
            if name not in PALETTE:
                continue
            col = PALETTE[name]
            if kind == "loss":
                tr = [(r["step"], r.get("policy_loss", r.get("loss"))) for r in d["train"] if r.get("step", 0) > 0]
                va = [(r["step"], r.get("policy_loss", r.get("loss"))) for r in d["val"] if r.get("step", 0) > 0]
                polyline(tr, x0, lambda v: sy_loss(v, lo_l, hi_l, y0), col["main"], 2.0, opacity=0.9)
                for s, v in va:
                    parts.append(f'<circle cx="{sx(s, x0):.1f}" cy="{sy_loss(float(v), lo_l, hi_l, y0):.1f}" r="3.6" fill="{BG}" stroke="{col["main"]}" stroke-width="2"/>')
            else:
                tr = [(r["step"], r["acc"]) for r in d["train"] if r.get("step", 0) > 0 and r.get("acc") is not None]
                v1 = [(r["step"], r["acc"]) for r in d["val"] if r.get("step", 0) > 0 and r.get("acc") is not None]
                v3 = [(r["step"], r["top3"]) for r in d["val"] if r.get("step", 0) > 0 and r.get("top3") is not None]
                vv = [(r["step"], r["value_acc"]) for r in d["val"] if r.get("step", 0) > 0 and r.get("value_acc") is not None]
                polyline(tr, x0, lambda v: sy_acc(v, hi_a, y0), col["main"], 1.5, opacity=0.5)
                polyline(v3, x0, lambda v: sy_acc(v, hi_a, y0), col["main"], 1.5, dash="5 4", opacity=0.8)
                polyline(vv, x0, lambda v: sy_acc(v, hi_a, y0), col["soft"], 1.5, dash="2 4", opacity=0.95)
                for s, v in v1:
                    parts.append(f'<circle cx="{sx(s, x0):.1f}" cy="{sy_acc(float(v), hi_a, y0):.1f}" r="3.6" fill="{BG}" stroke="{col["main"]}" stroke-width="2"/>')

    if not any(d["train"] for _, d in series):
        parts.append(f'<text x="{W / 2}" y="{H / 2}" fill="{MUTED}" font-size="15" text-anchor="middle">No training logs found yet</text>')

    parts.append(f'<text x="{pad_l}" y="{H - 12}" fill="{MUTED}" font-size="10.5">Solid: minibatch train metric · circles: validation · dashed: val top-3 · dotted: val value-head accuracy</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="reports/training_curves.svg")
    ap.add_argument("dirs", nargs="+", help="run directories containing train_log.jsonl")
    args = ap.parse_args()
    series = []
    for d in args.dirs:
        p = Path(d)
        series.append((p.name, load_log(p)))
    make_chart(series, Path(args.out))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

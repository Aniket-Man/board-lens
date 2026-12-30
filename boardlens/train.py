"""Train / fine-tune the BoardLens chess language model on real games.

Examples
--------
Pre-train on the broad pool::

    python -m boardlens.train --data data/processed/pretrain \
        --out checkpoints/pretrain --steps 4000 --batch-size 64 --lr 1e-3

Fine-tune the pre-trained model on the elite pool::

    python -m boardlens.train --data data/processed/finetune \
        --init checkpoints/pretrain/final.pt \
        --out checkpoints/finetune --steps 2500 --batch-size 64 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import ChessDataset, load_dataset
from .eval import evaluate_policy, sample_validation_positions
from .model import GPT, GPTConfig
from .tokenizer import describe_vocab

ROOT = Path(__file__).resolve().parents[1]


def detect_bf16_support() -> bool:
    """True if the CPU advertises AVX512-BF16 or AMX-BF16 (fast autocast)."""
    try:
        import subprocess
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout
        if "avx512_bf16" in out or "amx_bf16" in out or "amx_tile" in out:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        flags = Path("/proc/cpuinfo").read_text()
        return ("avx512_bf16" in flags) or ("amx_bf16" in flags)
    except Exception:  # noqa: BLE001
        return False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model: GPT, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "wte" not in name and "wpe" not in name and not name.endswith("ln_f.weight") \
                and not name.endswith("ln_f.bias"):
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8,
    )


def lr_at(step: int, base_lr: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    if step >= total:
        return min_lr
    prog = (step - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def batch_to_tensors(batch: dict, device: str) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(batch["input_ids"]).to(device),
        torch.from_numpy(batch["last_idx"]).to(device),
        torch.from_numpy(batch["legal_ids"]).to(device),
        torch.from_numpy(batch["legal_mask"]).to(device),
        torch.from_numpy(batch["target_idx"]).to(device),
        torch.from_numpy(batch["value_target"]).to(device),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="processed dataset directory (e.g. data/processed/pretrain)")
    ap.add_argument("--out", required=True, help="output directory for checkpoints + logs")
    ap.add_argument("--init", default="", help="checkpoint to initialise weights from (for fine-tuning)")
    ap.add_argument("--resume", default="", help="checkpoint to resume training from (weights + optimizer)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=132)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=0.0, help="final cosine LR (default: lr * 0.05)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--value-weight", type=float, default=0.25)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--mlp-mult", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-positions", type=int, default=1024)
    ap.add_argument("--val-batches", type=int, default=0, help="(unused, kept for CLI compatibility)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--time-limit-minutes", type=float, default=0.0, help="graceful stop after N minutes (0 = none)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (optional speedup)")
    ap.add_argument("--bf16", choices=["auto", "on", "off"], default="auto",
                    help="bfloat16 autocast on CPUs with AVX512-BF16/AMX (auto detects)")
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    set_seed(args.seed)
    bf16_hw = detect_bf16_support()
    use_bf16 = args.bf16 == "on" or (args.bf16 == "auto" and bf16_hw)
    print(f"Precision: {'bfloat16 autocast' if use_bf16 else 'float32'} "
          f"(hardware bf16 support: {bf16_hw}, threads: {torch.get_num_threads()})", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.data)
    print(f"Dataset: {args.data} | train positions {len(dataset.pos_pools[0]):,} | "
          f"val positions {len(dataset.pos_pools[1]):,} | games {dataset.n_games:,}", flush=True)

    # ---------------- model ----------------
    start_step = 0
    resume_state = None
    if args.resume:
        model, extra = GPT.load(args.resume)
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_state = payload.get("optimizer")
        start_step = int(payload.get("step", 0))
        cfg = model.cfg
        print(f"Resumed from {args.resume} at step {start_step}", flush=True)
    elif args.init:
        model, extra = GPT.load(args.init)
        cfg = model.cfg
        # allow fine-tuning-stage hyper-parameters that change regularisation
        cfg.dropout = args.dropout
        cfg.label_smoothing = args.label_smoothing
        cfg.value_weight = args.value_weight
        print(f"Initialised weights from {args.init} (step {extra.get('step', '?')})", flush=True)
    else:
        cfg = GPTConfig(
            block_size=args.block_size, n_layer=args.n_layer, n_head=args.n_head,
            n_embd=args.n_embd, mlp_mult=args.mlp_mult, dropout=args.dropout,
            label_smoothing=args.label_smoothing, value_weight=args.value_weight,
        )
        model = GPT(cfg)

    if cfg.block_size != args.block_size:
        print(f"  note: using block_size={cfg.block_size} from checkpoint config")
        args.block_size = cfg.block_size
    device = "cpu"
    model.to(device)
    model.train()
    if args.compile:
        model = torch.compile(model)

    total_params = model.num_params()
    non_emb = model.num_params(non_embedding=True)
    print(f"Model: {cfg.n_layer} layers, {cfg.n_head} heads, d_model {cfg.n_embd}, block {cfg.block_size} | "
          f"{total_params:,} params ({non_emb:,} non-embedding)", flush=True)

    min_lr = args.min_lr if args.min_lr > 0 else args.lr * 0.05
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state)

    log_path = out_dir / "train_log.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()
    log_f = open(log_path, "a", encoding="utf-8")

    def log(obj: dict) -> None:
        log_f.write(json.dumps(obj) + "\n")
        log_f.flush()

    # ---------------- validation set ----------------
    val_positions = sample_validation_positions(dataset, args.val_positions, seed=args.seed + 7, split=1)
    print(f"Validation positions: {len(val_positions)}", flush=True)

    meta = {
        "args": vars(args),
        "config": cfg.to_dict(),
        "params_total": total_params,
        "params_non_embedding": non_emb,
        "vocab": describe_vocab(),
        "dataset_meta": dataset.meta,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "threads": args.threads,
        "bf16": use_bf16,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
    }
    log({"type": "start", **meta})

    def save_checkpoint(step: int, name: str, val: dict | None = None) -> None:
        model_to_save = model._orig_mod if hasattr(model, "_orig_mod") else model
        payload = {
            "config": cfg.to_dict(),
            "model": model_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "extra": {"step": step, "val": val, "dataset": args.data, "run": args.out},
        }
        torch.save(payload, out_dir / name)

    last_val_step = -1
    last_val: dict | None = None

    def run_val(step: int) -> dict:
        nonlocal last_val_step, last_val
        t0 = time.time()
        m = model._orig_mod if hasattr(model, "_orig_mod") else model
        metrics = evaluate_policy(m, dataset, val_positions, batch_size=args.batch_size,
                                  block_size=args.block_size, device=device, use_bf16=use_bf16)
        metrics["ms"] = round((time.time() - t0) * 1000, 1)
        last_val_step = step
        last_val = metrics
        log({"type": "val", "step": step, **metrics})
        print(f"  val step {step:5d} | loss {metrics['loss']:.4f} (policy {metrics['policy_loss']:.4f}, "
              f"value {metrics['value_loss']:.4f}) | top1 {metrics['acc'] * 100:.1f}% "
              f"top3 {metrics['top3'] * 100:.1f}% | value acc {metrics['value_acc'] * 100:.1f}% | "
              f"ppl {metrics['perplexity']:.1f} | {metrics['ms']:.0f} ms", flush=True)
        model.train()
        return metrics

    # initial validation (step 0)
    best_val_loss = float("inf")
    best_step = start_step
    if start_step == 0:
        val = run_val(0)
        best_val_loss = val["loss"]
        log({"type": "train", "step": 0, "loss": val["policy_loss"], "policy_loss": val["policy_loss"],
             "value_loss": val["value_loss"], "acc": val["acc"], "value_acc": val["value_acc"],
             "lr": 0.0, "elapsed": 0.0})
        save_checkpoint(0, "best.pt", val)

    # ---------------- training loop ----------------
    rng = np.random.default_rng(args.seed + 1)
    pool = dataset.pos_pools[0]
    n_pool = len(pool)
    t_start = time.time()
    interval = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "acc": 0.0, "value_acc": 0.0, "n": 0}
    interval_start = time.time()
    step = start_step
    last_val = None
    stopped_early = False

    print(f"Training from step {step} to {args.steps} ...", flush=True)
    while step < args.steps:
        step += 1
        lr = lr_at(step - 1, args.lr, min_lr, args.warmup, args.steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        sel = rng.integers(0, n_pool, size=args.batch_size)
        batch = dataset.make_batch(pool[sel], block_size=args.block_size)
        idx, last_idx, legal_ids, legal_mask, target_idx, value_target = batch_to_tensors(batch, device)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(idx, last_idx, legal_ids, legal_mask, target_idx, value_target)
            loss = out["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        B = idx.size(0)
        interval["loss"] += loss.item() * B
        interval["policy_loss"] += out["policy_loss"].item() * B
        interval["value_loss"] += out["value_loss"].item() * B
        interval["acc"] += out["acc"].item() * B
        interval["value_acc"] += out["value_acc"].item() * B
        interval["n"] += B

        if step % args.log_every == 0 or step == args.steps:
            n = max(interval["n"], 1)
            now = time.time()
            rec = {
                "type": "train", "step": step,
                "loss": interval["loss"] / n, "policy_loss": interval["policy_loss"] / n,
                "value_loss": interval["value_loss"] / n, "acc": interval["acc"] / n,
                "value_acc": interval["value_acc"] / n, "lr": lr,
                "elapsed": round(now - t_start, 1),
                "ex_per_s": round(args.log_every * args.batch_size / max(now - interval_start, 1e-6), 1),
                "ms_per_step": round((now - interval_start) * 1000 / max(args.log_every, 1), 1),
            }
            log(rec)
            print(f"step {step:5d}/{args.steps} | loss {rec['loss']:.4f} (p {rec['policy_loss']:.4f}, "
                  f"v {rec['value_loss']:.4f}) | acc {rec['acc'] * 100:.1f}% | lr {lr:.2e} | "
                  f"{rec['ex_per_s']:.1f} ex/s | {rec['elapsed'] / 60:.1f} min", flush=True)
            for k in interval:
                interval[k] = 0.0 if k != "n" else 0
            interval["n"] = 0
            interval_start = now

        if args.val_every > 0 and step % args.val_every == 0:
            last_val = run_val(step)
            if last_val["loss"] < best_val_loss:
                best_val_loss = last_val["loss"]
                best_step = step
                save_checkpoint(step, "best.pt", last_val)

        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(step, f"step_{step:06d}.pt", last_val)

        if args.time_limit_minutes > 0 and (time.time() - t_start) / 60.0 >= args.time_limit_minutes:
            print(f"Time limit reached at step {step}; stopping gracefully.", flush=True)
            stopped_early = True
            break

    # ---------------- finalise ----------------
    final_val = last_val if (last_val is not None and last_val_step == step) else run_val(step)
    if final_val["loss"] < best_val_loss:
        best_val_loss = final_val["loss"]
        best_step = step
        save_checkpoint(step, "best.pt", final_val)
    save_checkpoint(step, "final.pt", final_val)
    summary = {
        "type": "summary", "steps_completed": step, "planned_steps": args.steps,
        "stopped_early": stopped_early, "final_val": final_val,
        "best_val_loss": best_val_loss, "best_step": best_step,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "params_total": total_params, "params_non_embedding": non_emb,
        "config": cfg.to_dict(), "dataset": args.data, "init": args.init, "resume": args.resume,
    }
    log(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_f.close()
    print(f"Done: step {step} | best val loss {best_val_loss:.4f} @ {best_step} | "
          f"val top1 {final_val['acc'] * 100:.1f}% top3 {final_val['top3'] * 100:.1f}% "
          f"value acc {final_val['value_acc'] * 100:.1f}% | saved to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

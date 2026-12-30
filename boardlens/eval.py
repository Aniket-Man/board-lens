"""Validation metrics for the BoardLens language model."""

from __future__ import annotations

import numpy as np
import torch


def sample_validation_positions(dataset, n_positions: int = 1024, seed: int = 7, split: int = 1) -> np.ndarray:
    """Deterministically sample held-out positions for validation."""
    pool = dataset.pos_pools[split]
    if len(pool) == 0:
        raise ValueError("dataset has no validation positions")
    rng = np.random.default_rng(seed)
    n = min(n_positions, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    return np.sort(pool[idx])


@torch.no_grad()
def evaluate_policy(model, dataset, positions: np.ndarray, batch_size: int = 64,
                    block_size: int | None = None, device: str = "cpu",
                    use_bf16: bool = False) -> dict:
    """Policy / value metrics on a fixed set of validation positions."""
    model.eval()
    block_size = block_size or model.cfg.block_size
    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
              "acc": 0.0, "top3": 0.0, "value_acc": 0.0, "soft_loss": 0.0}
    n = 0
    for i in range(0, len(positions), batch_size):
        batch = dataset.make_batch(positions[i:i + batch_size], block_size=block_size)
        idx = torch.from_numpy(batch["input_ids"]).to(device)
        last = torch.from_numpy(batch["last_idx"]).to(device)
        legal = torch.from_numpy(batch["legal_ids"]).to(device)
        mask = torch.from_numpy(batch["legal_mask"]).to(device)
        tgt = torch.from_numpy(batch["target_idx"]).to(device)
        vt = torch.from_numpy(batch["value_target"]).to(device)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(idx, last, legal, mask, tgt, vt)
        B = idx.size(0)
        logits = out["policy_logits"].float()
        top3 = logits.topk(min(3, logits.size(-1)), dim=-1).indices
        top3_hit = (top3 == tgt.unsqueeze(1)).any(dim=1).float().sum().item()
        # plain cross-entropy without label smoothing, for comparability
        ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="sum").item()
        totals["loss"] += out["loss"].item() * B
        totals["policy_loss"] += out["policy_loss"].item() * B
        totals["value_loss"] += out["value_loss"].item() * B
        totals["acc"] += (out["acc"].item() * B)
        totals["value_acc"] += (out["value_acc"].item() * B)
        totals["top3"] += top3_hit
        totals["soft_loss"] += ce
        n += B
    res = {k: v / max(n, 1) for k, v in totals.items()}
    res["n"] = n
    # Perplexity over the legal-move vocabulary
    res["perplexity"] = float(np.exp(min(res["soft_loss"], 50.0)))
    model.train()
    return res

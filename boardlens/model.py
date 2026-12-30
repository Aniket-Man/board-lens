"""BoardLens LM: a decoder-only GPT over the language of chess.

The model reads a sequence of board-lens tokens (the current position
serialised as 67 tokens) followed by recent move tokens and predicts the next
move.  Two heads sit on top of the final hidden state at the last real token:

* **Policy** — shares weights with the token embedding table (weight tying)
  and scores *only* the legal moves of the position.  Softmax over the legal
  moves gives a proper distribution over the ~20-40 moves on the board, so
  the model can never propose an illegal move.
* **Value** — a 3-way classifier (loss / draw / win) from the perspective of
  the side to move, trained on real game outcomes.  It powers look-ahead
  search in the engine.

The transformer itself is a textbook pre-LN GPT (learned positional
embeddings, multi-head causal self-attention via fused SDPA, GELU MLP).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import N_BOARD_TOKENS, VOCAB_SIZE


@dataclass
class GPTConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = 132          # 67 board tokens + BOS + up to 64 history moves
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    mlp_mult: float = 3.0
    dropout: float = 0.0
    bias: bool = False
    value_weight: float = 0.25     # weight of the value loss
    label_smoothing: float = 0.0

    @property
    def max_history(self) -> int:
        return self.block_size - N_BOARD_TOKENS - 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GPTConfig":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(cfg.mlp_mult * cfg.n_embd)
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.value_head = nn.Linear(cfg.n_embd, 3, bias=True)
        self.apply(self._init_weights)
        # GPT-2 style scaled init for residual output projections
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wpe.weight.numel()
            n -= self.wte.weight.numel()
            n += self.value_head.weight.numel() + self.value_head.bias.numel()
        return n

    # ------------------------------------------------------------------
    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def policy_logits(self, h_last: torch.Tensor, legal_ids: torch.Tensor,
                      legal_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Score only the legal moves (tied with the token embedding)."""
        legal_emb = self.wte(legal_ids)                 # [B, L, D]
        logits = torch.einsum("bd,bld->bl", h_last, legal_emb)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, float("-inf"))
        return logits

    def forward(self, idx: torch.Tensor, last_idx: torch.Tensor,
                legal_ids: torch.Tensor, legal_mask: torch.Tensor | None = None,
                target_idx: torch.Tensor | None = None,
                value_target: torch.Tensor | None = None):
        """Full forward pass.

        Returns a dict with ``h_last``, ``policy_logits``, ``value_logits``
        and (when targets are supplied) ``loss``, ``policy_loss``,
        ``value_loss``, ``acc`` and ``value_acc``.
        """
        h = self.hidden(idx)                              # [B, T, D]
        ar = torch.arange(idx.size(0), device=idx.device)
        h_last = h[ar, last_idx]                          # [B, D]
        logits = self.policy_logits(h_last, legal_ids, legal_mask)
        value_logits = self.value_head(h_last)
        out = {"h_last": h_last, "policy_logits": logits, "value_logits": value_logits}
        if target_idx is not None:
            policy_loss = F.cross_entropy(
                logits.float(), target_idx, label_smoothing=self.cfg.label_smoothing
            )
            pred = logits.argmax(dim=-1)
            acc = (pred == target_idx).float().mean()
            out["policy_loss"] = policy_loss
            out["acc"] = acc
            if value_target is not None:
                value_loss = F.cross_entropy(value_logits.float(), value_target)
                out["value_loss"] = value_loss
                out["value_acc"] = (value_logits.argmax(dim=-1) == value_target).float().mean()
                out["loss"] = policy_loss + self.cfg.value_weight * value_loss
            else:
                out["loss"] = policy_loss
        return out

    # ------------------------------------------------------------ checkpoint
    def save(self, path, extra: dict | None = None) -> None:
        payload = {"config": self.cfg.to_dict(), "model": self.state_dict()}
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> tuple["GPT", dict]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(GPTConfig.from_dict(payload["config"]))
        model.load_state_dict(payload["model"])
        model.eval()
        return model, payload.get("extra", {})


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

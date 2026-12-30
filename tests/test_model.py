import os
import tempfile
import unittest

import torch

from boardlens.model import GPT, GPTConfig
from boardlens.tokenizer import BOS_ID, N_BOARD_TOKENS, VOCAB_SIZE


def tiny_model() -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=2, n_head=2, n_embd=32, mlp_mult=2.0, block_size=132)
    return GPT(cfg)


class TestModel(unittest.TestCase):
    def test_config(self):
        cfg = GPTConfig()
        self.assertEqual(cfg.max_history, 132 - N_BOARD_TOKENS - 1)

    def test_forward_shapes_and_mask(self):
        model = tiny_model()
        B, T, L = 3, 132, 8
        idx = torch.randint(0, VOCAB_SIZE, (B, T))
        last = torch.tensor([67, 80, 131])
        legal = torch.randint(0, 4352, (B, L))
        mask = torch.ones(B, L, dtype=torch.bool)
        mask[0, 5:] = False
        tgt = torch.tensor([0, 2, 7])
        vt = torch.tensor([0, 1, 2])
        out = model(idx, last, legal, mask, tgt, vt)
        self.assertEqual(out["policy_logits"].shape, (B, L))
        self.assertEqual(out["value_logits"].shape, (B, 3))
        for k in ("loss", "policy_loss", "value_loss", "acc", "value_acc"):
            self.assertIn(k, out)
            self.assertTrue(torch.isfinite(out[k]).all())
        # masked positions must have probability zero
        probs = torch.softmax(out["policy_logits"].float(), dim=-1)
        self.assertEqual(float(probs[0, 5:].sum()), 0.0)
        self.assertAlmostEqual(float(probs[0].sum()), 1.0, places=5)

    def test_causality(self):
        model = tiny_model()
        model.eval()
        idx = torch.randint(0, VOCAB_SIZE, (1, 132))
        legal = torch.randint(0, 4352, (1, 4))
        last_a = torch.tensor([80])
        last_b = torch.tensor([131])
        ha = model.hidden(idx)[0, 80]
        hb = model.hidden(idx)[0, 131]
        self.assertFalse(torch.allclose(ha, hb))
        # changing a future token must not change an earlier hidden state
        idx2 = idx.clone()
        idx2[0, 100:] = torch.randint(0, VOCAB_SIZE, (32,))
        ha2 = model.hidden(idx2)[0, 80]
        self.assertTrue(torch.allclose(ha, ha2, atol=1e-6))

    def test_overfit_batch(self):
        model = tiny_model()
        B, T, L = 8, 80, 6
        torch.manual_seed(1)
        idx = torch.randint(0, VOCAB_SIZE, (B, T))
        idx[:, 67] = BOS_ID
        last = torch.full((B,), 70, dtype=torch.long)
        legal = torch.randint(0, 4352, (B, L))
        mask = torch.ones(B, L, dtype=torch.bool)
        tgt = torch.randint(0, L, (B,))
        vt = torch.randint(0, 3, (B,))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        first = None
        for _ in range(25):
            out = model(idx, last, legal, mask, tgt, vt)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
            if first is None:
                first = float(out["loss"])
        self.assertLess(float(out["loss"]), first * 0.5)

    def test_save_load(self):
        model = tiny_model()
        model.eval()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.pt")
            model.save(p, extra={"hello": 1})
            model2, extra = GPT.load(p)
            self.assertEqual(extra["hello"], 1)
            self.assertEqual(model2.cfg.n_embd, 32)
            x = torch.randint(0, VOCAB_SIZE, (1, 75))
            legal = torch.randint(0, 4352, (1, 5))
            self.assertTrue(torch.allclose(model.policy_logits(model.hidden(x)[0, -1:], legal),
                                           model2.policy_logits(model2.hidden(x)[0, -1:], legal)))


if __name__ == "__main__":
    unittest.main()

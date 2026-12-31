import os
import tempfile
import unittest

import torch

from boardlens.chess import Board
from boardlens.engine import BoardLensEngine, play_game, MAX_FORCING
from boardlens.model import GPT, GPTConfig


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.tmp = tempfile.TemporaryDirectory()
        model = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=32, mlp_mult=2.0, block_size=132))
        cls.path = os.path.join(cls.tmp.name, "tiny.pt")
        model.save(cls.path)
        cls.engine = BoardLensEngine(cls.path, threads=2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_analyze_startpos(self):
        info = self.engine.analyze([])
        self.assertEqual(info["status"], "ongoing")
        self.assertEqual(info["legal_count"], 20)
        self.assertEqual(len(info["policy"]), 5)
        self.assertAlmostEqual(sum(p["prob"] for p in info["policy"]) <= 1.0001, True)
        self.assertAlmostEqual(info["value"]["loss"] + info["value"]["draw"] + info["value"]["win"], 1.0, places=5)

    def test_choose_lm_legal(self):
        for seed in range(4):
            res = self.engine.choose_move([], mode="lm", temperature=1.0, seed=seed)
            self.assertIn(res["uci"], {self.engine._position_from_history([])[0].move_to_uci(m)
                                       for m in self.engine._position_from_history([])[0].legal_moves()})
            self.assertEqual(res["mode"], "lm")
            self.assertEqual(res["nodes"], 1)

    def test_choose_argmax_deterministic(self):
        a = self.engine.choose_move([], mode="lm", temperature=0.0)
        b = self.engine.choose_move([], mode="lm", temperature=0.0)
        self.assertEqual(a["uci"], b["uci"])

    def test_lookahead(self):
        res = self.engine.choose_move(["e2e4", "e7e5"], mode="lookahead", depth=2, width=4, temperature=0.0)
        board = Board()
        for u in ["e2e4", "e7e5"]:
            board.make_move(board.uci_to_move(u))
        legal = {board.move_to_uci(m) for m in board.legal_moves()}
        self.assertIn(res["uci"], legal)
        self.assertGreater(res["nodes"], 5)
        self.assertGreaterEqual(len(res["candidates"]), 4)
        self.assertLessEqual(len(res["candidates"]), 4 + MAX_FORCING)
        self.assertEqual(len({c["uci"] for c in res["candidates"]}), len(res["candidates"]))
        for c in res["candidates"]:
            self.assertIn(c["uci"], legal)
            self.assertTrue(c["pv_san"])
            self.assertTrue(0.0 <= c["q"] <= 1.0)
        self.assertTrue(any(c["chosen"] for c in res["candidates"]))
        self.assertEqual(sum(c["chosen"] for c in res["candidates"]), 1)
        self.assertGreaterEqual(res["depth_reached"], 1)
        self.assertGreater(res["qnodes"], 0)
        self.assertEqual(res["material_weight"], 0.6)
        self.assertIn("time_limit_ms", res)

    def test_lookahead_finds_mate_in_one(self):
        res = self.engine.choose_move(fen="7k/5ppp/8/8/8/8/8/R6K w - - 0 1",
                                      mode="lookahead", depth=2, width=6, temperature=0.0)
        self.assertEqual(res["uci"], "a1a8")
        self.assertEqual(res["san"], "Ra8#")
        chosen = next(c for c in res["candidates"] if c["chosen"])
        self.assertGreaterEqual(chosen["q"], 0.99)
        self.assertIn("Ra8#", chosen["pv_san"])

    def test_lookahead_wins_hanging_queen(self):
        res = self.engine.choose_move(fen="4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1",
                                      mode="lookahead", depth=2, width=6, temperature=0.0)
        self.assertEqual(res["uci"], "d1d5")
        self.assertEqual(res["san"], "Rxd5")
        cand = {c["uci"]: c for c in res["candidates"]}
        self.assertIn("d1d5", cand)
        self.assertTrue(cand["d1d5"]["chosen"])

    def test_quiescence_resolves_recapture(self):
        # Qxb2?? cxb2 loses the queen for a pawn.  With material-only leaf
        # evaluation the quiescence search alone must see the recapture.
        res = self.engine.choose_move(fen="4k3/8/8/8/8/2p5/1p6/1Q2K3 w - - 0 1",
                                      mode="lookahead", depth=1, width=8, temperature=0.0,
                                      material_weight=1.0)
        self.assertNotEqual(res["uci"], "b1b2")
        cand = {c["uci"]: c for c in res["candidates"]}
        self.assertIn("b1b2", cand)
        chosen = next(c for c in res["candidates"] if c["chosen"])
        self.assertLess(cand["b1b2"]["q"], chosen["q"] - 0.3)

    def test_terminal_position_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.choose_move(fen="rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")

    def test_illegal_history_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.analyze(["e2e5"])

    def test_play_game_short(self):
        # Random-weight tiny model with depth 1 search; game must be legal and finish/limit cleanly.
        out = play_game(self.engine, self.engine,
                        {"mode": "lookahead", "depth": 1, "width": 3, "temperature": 0.0},
                        {"mode": "lm", "temperature": 0.0},
                        max_plies=6, seed=1)
        self.assertEqual(len(out["moves"]), 6)
        self.assertIn(out["status"], ("ongoing", "checkmate", "stalemate", "draw-50", "draw-material", "draw-repetition"))


if __name__ == "__main__":
    unittest.main()

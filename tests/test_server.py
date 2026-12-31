import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import torch

import boardlens.server as server
from boardlens.model import GPT, GPTConfig


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_path = os.path.join(cls.tmp.name, "tiny.pt")
        model = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=32, mlp_mult=2.0, block_size=132))
        model.save(cls.model_path, extra={"step": 42, "val": {"acc": 0.5}})
        cls.old_app = server.APP
        server.APP = server.App(cls.model_path, threads=2)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        server.APP = cls.old_app
        cls.tmp.cleanup()

    # helpers -----------------------------------------------------------
    def get(self, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def post(self, path, obj):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=json.dumps(obj).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    # tests -------------------------------------------------------------
    def test_static_files(self):
        st, html = self.get("/")
        self.assertEqual(st, 200)
        self.assertIn(b"BoardLens", html)
        st, js = self.get("/app.js")
        self.assertEqual(st, 200)
        self.assertIn(b"BoardLens", js)
        st, css = self.get("/styles.css")
        self.assertEqual(st, 200)
        # path traversal is rejected
        st, _ = self.get("/..%2fREADME.md")
        self.assertEqual(st, 404)
        st, _ = self.get("/nope.txt")
        self.assertEqual(st, 404)

    def test_meta_endpoint(self):
        st, raw = self.get("/api/meta")
        self.assertEqual(st, 200)
        meta = json.loads(raw)
        self.assertTrue(meta["loaded"])
        self.assertEqual(meta["training"]["step"], 42)
        self.assertEqual(meta["config"]["n_layer"], 1)
        self.assertEqual(meta["vocab"]["total"], 4393)
        self.assertEqual(meta["defaults"]["mode"], "lookahead")
        self.assertEqual(meta["defaults"]["depth"], 3)
        self.assertEqual(meta["defaults"]["width"], 6)

    def test_health(self):
        st, raw = self.get("/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw), {"ok": True})

    def test_state_endpoint_flow(self):
        st, s = self.post("/api/state", {"moves": []})
        self.assertEqual(st, 200)
        self.assertEqual(s["turn"], "w")
        self.assertEqual(len(s["legal"]), 20)
        self.assertEqual(s["captured"], {"w": [], "b": []})
        self.assertEqual(s["material"]["diff"], 0)
        self.assertFalse(s["over"])
        # scholars mate
        moves = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
        st, s = self.post("/api/state", {"moves": moves})
        self.assertEqual(st, 200)
        self.assertEqual(s["status"], "checkmate")
        self.assertEqual(s["result"], "1-0")
        self.assertTrue(s["over"])
        self.assertEqual(s["sans"][-1], "Qxf7#")
        self.assertEqual(s["material"]["diff"], 1)  # Qxf7 won a pawn for White
        self.assertEqual(s["material"]["w"], 39)
        self.assertEqual(s["material"]["b"], 38)
        self.assertEqual(s["captured_value"], {"w": 1, "b": 0})
        self.assertEqual(s["captured"]["w"], ["p"])
        # illegal move and malformed input
        st, err = self.post("/api/state", {"moves": ["e2e5"]})
        self.assertEqual(st, 400)
        self.assertIn("Illegal move", err["error"])
        st, err = self.post("/api/state", {"moves": "e2e4"})
        self.assertEqual(st, 400)
        st, err = self.post("/api/state", {"moves": ["xx"]})
        self.assertEqual(st, 400)

    def test_analyze_endpoint(self):
        st, info = self.post("/api/analyze", {"moves": ["e2e4", "e7e5"], "top": 5})
        self.assertEqual(st, 200)
        self.assertEqual(info["turn"], "w")
        self.assertEqual(info["legal_count"], 29)
        self.assertEqual(len(info["policy"]), 5)
        probs = [p["prob"] for p in info["policy"]]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertTrue(0.0 < probs[0] <= 1.0)
        v = info["value"]
        self.assertAlmostEqual(v["loss"] + v["draw"] + v["win"], 1.0, places=5)
        self.assertAlmostEqual(v["expected"], v["win"] + 0.5 * v["draw"], places=6)

    def test_engine_endpoint_lookahead_and_lm(self):
        st, res = self.post("/api/engine", {"moves": ["e2e4"], "mode": "lookahead",
                                            "temperature": 0, "depth": 2, "width": 4})
        self.assertEqual(st, 200)
        mv = res["move"]
        self.assertEqual(mv["promotion"], None)
        self.assertEqual(len(mv["uci"]), 4)
        self.assertEqual(res["analysis"]["mode"], "lookahead")
        self.assertEqual(res["analysis"]["depth"], 2)
        self.assertEqual(res["analysis"]["width"], 4)
        self.assertGreaterEqual(len(res["analysis"]["candidates"]), 4)
        self.assertEqual(sum(c["chosen"] for c in res["analysis"]["candidates"]), 1)
        self.assertGreaterEqual(res["analysis"]["depth_reached"], 1)
        self.assertGreater(res["analysis"]["qnodes"], 0)
        self.assertIn("evals", res["analysis"])
        for c in res["analysis"]["candidates"]:
            self.assertTrue(0.0 <= c["q"] <= 1.0)
            self.assertTrue(c["pv_san"])
            self.assertIn(c["bound"], (None, "upper"))
        self.assertEqual(res["analysis"]["state"]["turn"], "w")   # after black's reply
        self.assertEqual(res["analysis"]["state"]["sans"][0], "e4")
        # pure LM mode returns a legal move with 1 node
        st, res2 = self.post("/api/engine", {"moves": [], "mode": "lm", "temperature": 0.8, "seed": 3})
        self.assertEqual(st, 200)
        self.assertEqual(res2["analysis"]["nodes"], 1)
        self.assertEqual(res2["analysis"]["mode"], "lm")
        self.assertIn(res2["move"]["uci"], self.post("/api/state", {"moves": []})[1]["legal"])

    def test_engine_clamps_depth_width_and_time(self):
        st, res = self.post("/api/engine", {"moves": [], "mode": "lookahead",
                                            "depth": 99, "width": 99, "time_limit_ms": 150})
        self.assertEqual(st, 200)
        a = res["analysis"]
        self.assertEqual(a["depth"], 4)
        self.assertEqual(a["width"], 16)
        self.assertEqual(a["time_limit_ms"], 150.0)
        self.assertGreaterEqual(a["depth_reached"], 1)
        self.assertLessEqual(a["depth_reached"], 4)
        self.assertIn(res["move"]["uci"], self.post("/api/state", {"moves": []})[1]["legal"])
        # invalid engine parameter types are rejected
        st, err = self.post("/api/engine", {"moves": [], "depth": "deep"})
        self.assertEqual(st, 400)
        self.assertIn("invalid engine parameters", err["error"])

    def test_engine_rejects_terminal_position(self):
        moves = ["f2f3", "e7e5", "g2g4", "d8h4"]
        st, err = self.post("/api/engine", {"moves": moves, "mode": "lookahead"})
        self.assertEqual(st, 400)
        self.assertIn("already over", err["error"])

    def test_promotion_move_reports_promotion_letter(self):
        # white pawn on g7 can promote on g8 (4 options)
        info = server.APP.engine.analyze(fen="4k3/6P1/8/8/8/8/8/4K3 w - - 0 1")
        self.assertEqual(info["legal_count"], 9)   # 5 king moves + 4 promotions
        # direct helper checks
        self.assertEqual(server._promo_letter(5), "q")
        self.assertEqual(server._promo_letter(4), "r")
        self.assertEqual(server._promo_letter(3), "b")
        self.assertEqual(server._promo_letter(2), "n")
        self.assertEqual(server._sq_name(0x77), "h8")
        # engine on a promotion-only position returns a 5-char UCI ending in a piece letter
        res = server.APP.engine.choose_move(fen="4k3/P7/8/8/8/8/8/4K3 w - - 0 1", mode="lm",
                                            temperature=0.0)
        self.assertEqual(len(res["uci"]), 5)
        self.assertTrue(res["uci"].startswith("a7a8"))
        self.assertIn(res["uci"][4], "qrbn")


if __name__ == "__main__":
    unittest.main()

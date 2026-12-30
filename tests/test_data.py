import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from boardlens.chess import Board, START_FEN
from boardlens.data import (
    build_pool, iter_pgn_games, load_games_from_pgn, movetext_to_sans, scan_sources, strip_movetext,
)
from boardlens.tokenizer import BOS_ID, move_to_id

GAMES = [
    ("Scholar's mate", "e4 e5 Qh5 Nc6 Bc4 Nf6 Qxf7#", "1-0"),
    ("Draw line", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 h6 Bh4 b6", "1/2-1/2"),
    ("Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be2 e5 Nb3 Be7 O-O O-O", "1-0"),
    ("QGD", "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5 Bg2 Nb6 Nf3 Nc6 O-O Be7", "0-1"),
    ("Kings gambit", "f4 e5 fxe5 d6 exd6 Bxd6 Nf3 Nf6 g3 Nc6 Bg2 O-O", "1/2-1/2"),
]


def make_game(idx, w="White", b="Black", welo="2400", belo="2400"):
    name, moves, result = GAMES[idx % len(GAMES)]
    return (
        f'[Event "Test {name}"]\n[Site "Local"]\n[Date "2024.01.0{idx % 9 + 1}"]\n'
        f'[White "{w}"]\n[Black "{b}"]\n[Result "{result}"]\n'
        f'[WhiteElo "{welo}"]\n[BlackElo "{belo}"]\n\n'
        f'1. {moves} {result}\n'
    )


def make_pgn(n_games=5, duplicate=False):
    parts = [make_game(i, f"Player{i}", f"Rival{i}") for i in range(n_games)]
    if duplicate:
        parts.append(make_game(0, "Player0", "Rival0"))
    return "\n".join(parts)


class TestPgnParsing(unittest.TestCase):
    def test_iter_pgn_games(self):
        games = list(iter_pgn_games(make_pgn(2)))
        self.assertEqual(len(games), 2)
        tags, text = games[0]
        self.assertEqual(tags["White"], "Player0")
        self.assertTrue("Qxf7#" in text)

    def test_strip_movetext_comments_and_variations(self):
        raw = "1. e4 {best by test} e5 (1... c5 2. Nf3 (2. c3 d5)) 2. Nf3 Nc6 $1 3. Bb5"
        stripped = strip_movetext(raw)
        self.assertNotIn("{", stripped)
        self.assertNotIn("(", stripped)
        self.assertIn("2. Nf3 Nc6", stripped)
        sans, result = movetext_to_sans(raw + " a6 1-0")
        self.assertEqual(sans, ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"])
        self.assertEqual(result, "1-0")

    def test_movetext_annotations(self):
        sans, result = movetext_to_sans("1.e4! e5?! 2.Nf3+ {comment} Nc6!? 1/2-1/2")
        self.assertEqual(sans, ["e4", "e5", "Nf3+", "Nc6"])
        self.assertEqual(result, "1/2-1/2")

    def test_load_games_filters_variants_and_unfinished(self):
        pgn = make_pgn(1)
        pgn += (
            '\n[Event "Setup"]\n[SetUp "1"]\n[FEN "8/8/8/8/8/8/4K3/7k w - - 0 1"]\n'
            '[Result "1-0"]\n\n1. Kf2 1-0\n'
            '\n[Event "Unfinished"]\n[White "A"]\n[Black "B"]\n\n1. e4 e5 *\n'
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.pgn"
            p.write_text(pgn, encoding="utf-8")
            recs = load_games_from_pgn(p)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["result"], "1-0")
        self.assertEqual(recs[0]["sans"][-1], "Qxf7#")

    def test_scan_dedupes_and_classifies_pools(self):
        pgn = make_pgn(4, duplicate=True)
        # make one more game with low ratings -> broad; default 2400 games -> broad too
        pgn += "\n" + make_game(1, "Low1", "Low2", "2200", "2150")
        pgn += "\n" + make_game(2, "GM1", "GM2", "2700", "2650")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.pgn"
            p.write_text(pgn, encoding="utf-8")
            scan = scan_sources(Path(d), elite_elo=2500, verbose=False)
        self.assertEqual(scan["stats"]["duplicates"], 1)
        self.assertEqual(len(scan["pools"]["elite"]), 1)
        self.assertEqual(len(scan["pools"]["broad"]), 5)   # 4 base + 1 low-rated


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.pgn_path = root / "games.pgn"
        cls.pgn_path.write_text(make_pgn(5), encoding="utf-8")
        scan = scan_sources(root, elite_elo=2500, verbose=False)
        cls.games = scan["pools"]["broad"]
        cls.pool_dir = root / "pool"
        cls.summary = build_pool("testpool", cls.games, cls.pool_dir, workers=1,
                                 min_plies=4, max_plies=400, val_every=5, chunk_size=2, seed=7)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_summary(self):
        s = self.summary
        self.assertEqual(s["games_ok"], 5)
        self.assertEqual(s["train_games"], 4)
        self.assertEqual(s["val_games"], 1)
        self.assertEqual(s["positions"], 7 + 14 + 16 + 14 + 12)
        self.assertEqual(s["games_failed"], 0)
        meta = json.loads((self.pool_dir / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["positions"], s["positions"])
        # Regression: chunk merging must offset legal lists by legal-move count,
        # not by position count.  Classic chess averages ~30 legal moves; tiny
        # values mean ragged offsets were shifted across chunks.
        self.assertGreater(meta["avg_legal_moves"], 15.0)
        self.assertGreater(s["legal_moves_total"], s["positions"] * 15)

    def test_all_positions_have_valid_legal_lists(self):
        from boardlens.data import load_dataset
        ds = load_dataset(self.pool_dir)
        lens = np.diff(np.asarray(ds.legal_offsets, dtype=np.int64))
        self.assertEqual(len(lens), ds.n_positions)
        self.assertTrue((lens > 0).all())
        self.assertTrue((np.asarray(ds.target_idx) < lens).all())
        # Every stored target move must be in that position's legal list.
        for pos in range(ds.n_positions):
            start = int(ds.legal_offsets[pos])
            end = int(ds.legal_offsets[pos + 1])
            tgt = int(ds.target_idx[pos])
            self.assertLess(tgt, end - start)
            ids = np.asarray(ds.legal_ids[start:end])
            self.assertEqual(ids[tgt], int(ds.played[pos]))
        # A batch from every game, with random positions, must have sane masks.
        rng = np.random.default_rng(0)
        sel = rng.integers(0, ds.n_positions, size=128)
        batch = ds.make_batch(sel, block_size=132)
        self.assertTrue((batch["legal_mask"].sum(axis=1) >= 1).all())
        self.assertTrue((batch["target_idx"] < batch["legal_mask"].sum(axis=1)).all())

    def test_dataset_batch_alignment(self):
        from boardlens.data import load_dataset
        ds = load_dataset(self.pool_dir)
        self.assertEqual(len(ds.pos_pools[0]) + len(ds.pos_pools[1]), 63)
        self.assertGreater(len(ds.pos_pools[0]), len(ds.pos_pools[1]))
        # position 0 is the start of whichever game was shuffled first;
        # find a game that starts with 1. e4 (game index with 7 plies = the mate game)
        game = next(g for g in range(ds.n_games) if ds.game_plies[g] == 7)
        start = int(ds.game_offsets[game])
        b = Board(START_FEN)
        played_ids = []
        for ply in range(4):
            legal = b.legal_moves()
            san = ["e4", "e5", "Qh5", "Nc6"][ply]
            mv = b.parse_san(san, legal=legal)
            played_ids.append(move_to_id(mv))
            b.make_move(mv)
        batch = ds.make_batch(np.array([start, start + 1, start + 3]), block_size=132)
        self.assertEqual(batch["input_ids"].shape, (3, 132))
        self.assertTrue(np.all(batch["input_ids"][:, 67] == BOS_ID))
        # position start+3 (4th move, Qh5) has history e4, e5, Qh5? no: 3 moves before it
        self.assertEqual(batch["last_idx"][2], 67 + 3)
        self.assertEqual(batch["input_ids"][2, 68:71].tolist(), played_ids[:3])
        self.assertEqual(batch["last_idx"][0], 67)
        # target of position start+3 is Nc6
        board = Board(START_FEN)
        for san in ["e4", "e5", "Qh5"]:
            board.make_move(board.parse_san(san))
        legal = board.legal_moves()
        target = legal.index(board.parse_san("Nc6", legal=legal))
        self.assertEqual(int(batch["target_idx"][2]), target)
        # value target from side to move (white won the mate game)
        self.assertEqual(int(batch["value_target"][0]), 2)
        # legal mask length equals number of legal moves
        self.assertEqual(int(batch["legal_mask"][0].sum()), 20)
        self.assertEqual(int(batch["legal_mask"][2].sum()), len(legal))
        # legal ids of the first position are the 20 start moves
        legal0 = [move_to_id(m) for m in Board().legal_moves()]
        self.assertEqual(batch["legal_ids"][0, :20].tolist(), legal0)

    def test_long_history_truncated_to_block_size(self):
        from boardlens.data import load_dataset
        ds = load_dataset(self.pool_dir)
        # small block size 80 -> history window 12 moves
        batch = ds.make_batch(np.array([3, 6]), block_size=80)
        self.assertLessEqual(int(batch["last_idx"].max()), 79)
        self.assertEqual(int(batch["last_idx"][1]), 67 + 6)


if __name__ == "__main__":
    unittest.main()

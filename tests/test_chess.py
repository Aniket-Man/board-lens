import unittest

from boardlens.chess import Board, START_FEN, WHITE, BLACK, PAWN


class TestPerft(unittest.TestCase):
    def test_startpos(self):
        b = Board(START_FEN)
        self.assertEqual([b.perft(d) for d in (1, 2, 3)], [20, 400, 8902])

    def test_kiwipete(self):
        b = Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        self.assertEqual([b.perft(d) for d in (1, 2, 3)], [48, 2039, 97862])

    def test_position3(self):
        b = Board("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")
        self.assertEqual([b.perft(d) for d in (1, 2, 3, 4)], [14, 191, 2812, 43238])

    def test_position4_promotions(self):
        b = Board("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
        self.assertEqual([b.perft(d) for d in (1, 2, 3)], [6, 264, 9467])

    def test_position5(self):
        b = Board("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8")
        self.assertEqual([b.perft(d) for d in (1, 2, 3)], [44, 1486, 62379])

    def test_startpos_depth4(self):
        self.assertEqual(Board().perft(4), 197281)


class TestRules(unittest.TestCase):
    def test_zobrist_incremental_matches_recompute(self):
        b = Board()
        for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "e1g1", "f8e7"]:
            legal = b.legal_moves()
            mv = next(m for m in legal if b.move_to_uci(m) == uci)
            b.make_move(mv)
            self.assertEqual(b.zobrist, b._compute_zobrist(), f"after {uci}")
        fen = b.fen()
        for _ in range(10):
            b.unmake_move()
            self.assertEqual(b.zobrist, b._compute_zobrist())
        self.assertEqual(b.fen(), START_FEN)

    def test_fen_roundtrip(self):
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 3 12",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ]:
            self.assertEqual(Board(fen).fen(), fen)

    def test_castling_san_and_parse(self):
        b = Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        for uci, san in [("e1g1", "O-O"), ("e1c1", "O-O-O"), ("a1a5", "Ra5"), ("h1h5", "Rh5")]:
            mv = next(m for m in b.legal_moves() if b.move_to_uci(m) == uci)
            self.assertEqual(b.san(mv), san)
            self.assertEqual(b.parse_san(san), mv)
        b = Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
        for uci, san in [("e8g8", "O-O"), ("e8c8", "O-O-O")]:
            mv = next(m for m in b.legal_moves() if b.move_to_uci(m) == uci)
            self.assertEqual(b.san(mv), san)
        # cannot castle through check
        b = Board("r3k2r/8/8/8/8/5r2/8/R3K2R w KQkq - 0 1")
        self.assertNotIn("e1g1", [b.move_to_uci(m) for m in b.legal_moves()])

    def test_en_passant(self):
        b = Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
        mv = b.parse_san("exf6")
        self.assertEqual(b.move_to_uci(mv), "e5f6")
        self.assertEqual(b.san(mv), "exf6")
        self.assertEqual(b.b[0x45], 9)        # black pawn on f5 before the capture
        b.make_move(mv)
        self.assertEqual(b.b[0x45], 0)        # captured pawn on f5 is gone
        self.assertEqual(b.b[0x55], 1)        # white pawn landed on f6
        b.unmake_move()
        self.assertEqual(b.b[0x45], 9)        # black pawn restored on f5

    def test_promotions(self):
        b = Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        mv = b.parse_san("a8=Q+")
        self.assertEqual(b.move_to_uci(mv), "a7a8q")
        self.assertEqual(b.san(mv), "a8=Q+")
        b = Board("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.assertEqual(b.san(b.parse_san("a8=Q")), "a8=Q")   # knight on b8 blocks the check
        mv2 = b.parse_san("axb8=N")
        self.assertEqual(b.move_to_uci(mv2), "a7b8n")
        self.assertEqual(b.san(mv2), "axb8=N")
        b.make_move(mv2)
        self.assertEqual(b.b[0x71], 2 | 0)  # white knight on b8
        b.unmake_move()
        self.assertEqual(b.b[0x60], 1)      # white pawn back on a7
        self.assertEqual(b.b[0x71], 10)     # black knight restored on b8

    def test_disambiguation(self):
        b = Board("4k3/8/8/8/8/2N1N3/8/4K3 w - - 0 1")
        c3 = next(m for m in b.legal_moves() if b.move_to_uci(m) == "c3d5")
        e3 = next(m for m in b.legal_moves() if b.move_to_uci(m) == "e3d5")
        self.assertEqual(b.san(c3), "Ncd5")
        self.assertEqual(b.san(e3), "Ned5")
        self.assertEqual(b.parse_san("Ncd5"), c3)
        self.assertEqual(b.parse_san("Ned5"), e3)
        # rank disambiguation
        b = Board("4k3/8/8/8/8/R7/8/R3K3 w - - 0 1")
        a1 = next(m for m in b.legal_moves() if b.move_to_uci(m) == "a1a2")
        a3 = next(m for m in b.legal_moves() if b.move_to_uci(m) == "a3a2")
        self.assertEqual(b.san(a1), "R1a2")
        self.assertEqual(b.san(a3), "R3a2")

    def test_checkmate_stalemate(self):
        b = Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        self.assertEqual(b.status(), "checkmate")
        b = Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(b.status(), "stalemate")

    def test_threefold_and_fifty_move(self):
        b = Board()
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
            mv = next(m for m in b.legal_moves() if b.move_to_uci(m) == uci)
            b.make_move(mv)
        self.assertEqual(b.status(), "draw-repetition")
        b = Board("8/8/4k3/8/8/4K3/8/7R w - - 100 60")
        self.assertEqual(b.status(), "draw-50")

    def test_insufficient_material(self):
        self.assertEqual(Board("8/8/4k3/8/8/4K3/8/8 w - - 0 1").status(), "draw-material")
        self.assertEqual(Board("8/8/4k3/8/8/4K3/8/5B2 w - - 0 1").status(), "draw-material")
        self.assertEqual(Board("2b1k3/8/4K3/8/8/8/8/5B2 w - - 0 1").status(), "draw-material")
        self.assertEqual(Board("3bk3/8/4K3/8/8/8/8/5B2 w - - 0 1").status(), "ongoing")

    def test_legal_captures_matches_filtered_moves(self):
        cases = [
            START_FEN,
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # en passant
            "4r2k/8/8/8/8/8/3nR3/4K3 w - - 0 1",                            # pinned rook
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",                               # promotions
            "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",                             # capture-promotions
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ]
        for fen in cases:
            b = Board(fen)
            expected = []
            for mv in b.legal_moves():
                frm, to, promo = mv
                is_ep = ((b.b[frm] & 7) == PAWN and b.ep >= 0 and to == b.ep
                         and (to & 7) != (frm & 7))
                if promo or b.b[to] or is_ep:
                    expected.append(mv)
            self.assertEqual(set(b.legal_captures()), set(expected), fen)
            self.assertEqual(
                set(b.legal_captures(include_promotions=False)),
                {mv for mv in expected if mv[2] == 0},
                fen,
            )
        b = Board("4r2k/8/8/8/8/8/3nR3/4K3 w - - 0 1")
        caps = {b.move_to_uci(m) for m in b.legal_captures()}
        self.assertNotIn("e2d2", caps)       # pinned rook cannot capture the knight
        self.assertIn("e2e8", caps)          # capturing the pinning rook is legal
        b = Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
        self.assertIn("e5f6", {b.move_to_uci(m) for m in b.legal_captures()})

    def test_parse_san_annotations(self):
        b = Board()
        self.assertEqual(b.move_to_uci(b.parse_san("e4!?")), "e2e4")
        self.assertEqual(b.move_to_uci(b.parse_san("Nf3+")), "g1f3")
        b = Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(b.move_to_uci(b.parse_san("0-0")), "e1g1")


if __name__ == "__main__":
    unittest.main()

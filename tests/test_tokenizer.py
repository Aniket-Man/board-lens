import unittest

import numpy as np

from boardlens.chess import Board, START_FEN
from boardlens.tokenizer import (
    BOS_ID, MOVE_VOCAB, PAD_ID, POSITION_CODE_LENGTH, SQUARE_BASE, VOCAB_SIZE,
    board_lens_tokens, codes_to_tokens, id_to_move, legal_move_ids, move_to_id,
    pack_position, unpack_position_codes,
)


class TestTokenizer(unittest.TestCase):
    def test_vocab_layout(self):
        self.assertEqual(MOVE_VOCAB, 4352)
        self.assertEqual(BOS_ID, 4352)
        self.assertEqual(VOCAB_SIZE, 4393)
        self.assertLess(BOS_ID, SQUARE_BASE)
        self.assertLess(SQUARE_BASE, VOCAB_SIZE)
        self.assertLess(PAD_ID, MOVE_VOCAB)

    def test_roundtrip_all_legal_moves(self):
        fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        ]
        seen = set()
        for fen in fens:
            b = Board(fen)
            for mv in b.legal_moves():
                tid = move_to_id(mv)
                self.assertTrue(0 <= tid < MOVE_VOCAB)
                self.assertEqual(id_to_move(tid), mv)
                seen.add(tid)
        self.assertEqual(len(seen), len(set(seen)))

    def test_legal_ids_match_legal_moves(self):
        b = Board()
        ids = legal_move_ids(b)
        self.assertEqual(len(ids), 20)
        self.assertEqual(len(set(ids)), 20)
        self.assertEqual(set(ids), {move_to_id(m) for m in b.legal_moves()})

    def test_pack_unpack_roundtrip(self):
        fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R b KQ - 7 42",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        ]
        packed = np.stack([np.frombuffer(pack_position(Board(f)), dtype=np.uint8) for f in fens])
        codes = unpack_position_codes(packed)
        self.assertEqual(codes.shape, (len(fens), POSITION_CODE_LENGTH))
        for i, fen in enumerate(fens):
            b = Board(fen)
            self.assertEqual(int(codes[i, 64]), b.turn)
            self.assertEqual(int(codes[i, 65]), b.castling)
            self.assertEqual(int(codes[i, 66]), 0 if b.ep < 0 else (b.ep & 7) + 1)
            toks = codes_to_tokens(codes[i:i + 1])[0].tolist()
            self.assertEqual(toks, board_lens_tokens(b))
            self.assertTrue(all(SQUARE_BASE <= t < VOCAB_SIZE for t in toks))
        # squares: empty board except kings
        b = Board("8/8/4k3/8/8/4K3/8/8 w - - 0 1")
        c = unpack_position_codes(np.frombuffer(pack_position(b), dtype=np.uint8)[None, :])[0]
        self.assertEqual(int(c[28]), 0)            # e4 (rank 4, file e) empty
        self.assertEqual(int(c[44]), 12)           # e6 black king (class 7+5 = 12)
        self.assertEqual(int(c[20]), 6)            # e3 white king (rank 3, file e)


if __name__ == "__main__":
    unittest.main()

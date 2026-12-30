"""BoardLens — a chess engine powered by a from-scratch language model.

Everything in this package is implemented from first principles on top of the
Python standard library, NumPy and PyTorch:

* ``boardlens.chess``     — a complete chess rules engine (move generation,
  SAN/FEN, draw rules, perft).
* ``boardlens.tokenizer`` — the "language of chess": a 4354-token vocabulary
  of from-square -> to-square moves, plus sequence encoding helpers.
* ``boardlens.data``      — real Lichess PGN ingestion and dataset building.
* ``boardlens.model``     — a decoder-only GPT over move sequences with a
  legal-move-restricted policy head and a game-outcome value head.
* ``boardlens.train``     — pre-training and fine-tuning loops.
* ``boardlens.engine``    — playing / look-ahead search with the LM.
* ``boardlens.server``    — local web app + JSON API.
"""

__version__ = "1.0.0"

# BoardLens

**A chess engine that speaks in moves.** BoardLens is a chess engine built from
scratch — its own rules, its own tokenizer, and a small GPT language model trained
end-to-end on real tournament games. It does not use Stockfish, a chess library,
or any pre-trained model. At every position it simply predicts the next move,
one token at a time, and a value head estimates who is winning.

```
[64 square tokens][side][castling][en-passant][BOS][ move ][ move ] ... [ move ]
        └────────── the position ──────────┘        └─ recent history ─┘  └─ predict next move
```

---

## What is in the box

| Piece | What it does |
|---|---|
| `boardlens/chess.py` | Complete 0x88 chess rules engine written from scratch: move generation, castling, en passant, promotion, SAN/FEN, zobrist hashing, repetition / fifty-move / insufficient-material draws. Verified with perft and 2,000+ real games diff-tested move-for-move against a reference implementation. |
| `boardlens/tokenizer.py` | A 4,393-token chess vocabulary: 4,352 move tokens (one per from→to pair, plus promotions), a `BOS` token and 67 "board lens" tokens that serialise a position. |
| `boardlens/model.py` | A decoder-only GPT (1.24M parameters, 4 layers, 4 heads, d_model 128) with two heads: a **policy head** tied to the move embeddings that scores only legal moves, and a **value head** that predicts loss / draw / win from the side to move. |
| `boardlens/data.py` | Ingests real PGN archives, deduplicates games, replays every game through our own rules engine and writes memory-mappable datasets with the played move, all legal moves, the packed position and the game result. |
| `boardlens/train.py` | Training loop: AdamW, cosine learning-rate schedule with warm-up, gradient clipping, validation metrics, checkpointing and JSONL logs. Optional bfloat16 autocast on CPUs with AVX512-BF16 / AMX. |
| `boardlens/engine.py` | Playing engine. **Pure LM** samples the policy distribution directly. **Lookahead** expands the top-*k* policy moves, calls the value head on the opponent's most likely replies, and blends value with the policy prior. |
| `boardlens/server.py` + `web/` | A local web app: a polished board UI with click-to-move, an evaluation bar, the language model's top predictions, engine settings, move history, and a "Watch model" self-play mode. |
| `boardlens/cli.py` | Terminal tools: `analyze`, `play` and `selfplay`. |
| `.github/workflows/train.yml` | Fetches the data, builds the datasets, pre-trains, fine-tunes and uploads checkpoints/logs — all on GitHub Actions runners. |

---

## How the chess language works

Chess is already a language; BoardLens writes it down as tokens.

* **Move tokens (0–4351).** An ordinary move is `from * 64 + to`. Captures,
  checks and castling need no special casing — they are properties of the
  position. Promotions use a 256-token block. A padding token (`0`) is never a
  legal move because it decodes to `a1 → a1`.
* **Board-lens tokens (4353–4392).** Instead of forcing the model to remember the
  board from the beginning of the game, every window starts with a fresh snapshot
  of the current position: 64 square tokens (13 piece classes: empty, white
  P–K, black P–K), a side-to-move token, a castling-rights token and an
  en-passant file token. The 64 square tokens share 13 token ids, so position is
  carried by the order of the sequence.
* **Sequence.** `[67 board tokens][BOS][up to 64 recent move tokens][PAD…]`.
  The model's target is the played move at the last real position.
* **Policy head.** The final hidden state is dotted with the embeddings of the
  position's *legal* move tokens only. Softmax over those gives a proper
  distribution over the 20–40 legal moves, so the model can never play an
  illegal move. The output layer is tied to the move-token embedding table.
* **Value head.** A linear classifier over `{loss, draw, win}` from the side to
  move's perspective, trained on the actual result of the game.

Because the model is causal, a single forward pass gives the policy and value for
the final position. Lookahead works by re-running the network on candidate
positions.

---

## Data: real games from the internet

Training data comes from [PGN Mentor](https://www.pgnmentor.com/files.html)
player collections — archives of real classical tournament games from 52 top
players, from Morphy and Lasker to Carlsen, Firouzja and Gukesh. Every game is
replayed from the initial position with our own move generator; any game with an
illegal move is rejected, which doubles as a continuous rules-engine test.

Deduplicated games are split into two disjoint pools:

* **Broad pool** — games where at least one player is below 2500 Elo (or
  unrated): a wide mix of eras, styles and strength. Used for **pre-training**.
* **Elite pool** — games where *both* players are rated 2500+: modern super-GM
  chess. Used for **fine-tuning**.

Each game contributes every position: the position snapshot, the move played,
the full legal move list, and the game result encoded from the side to move.
Validation positions come from a held-out slice of games (every 40th game after
a seeded shuffle) and are never trained on.

---

## Training on GitHub Actions

Training runs on GitHub-hosted `ubuntu-latest` runners via
[`.github/workflows/train.yml`](.github/workflows/train.yml), triggered manually
with `workflow_dispatch`:

1. Install CPU PyTorch (uses bfloat16 autocast automatically when the runner CPU
   supports AVX512-BF16 / AMX).
2. Run the unit tests.
3. Download 52 PGN Mentor collections (`scripts/fetch_data.py`).
4. Build the pre-training and fine-tuning datasets (`python -m boardlens.data build`).
5. **Pre-train** the GPT on the broad pool.
6. **Fine-tune** on the elite pool, starting from the pre-trained weights.
7. Upload checkpoints, training logs and dataset reports as workflow artifacts.

Locally the same commands work (with any Python 3.12 + PyTorch CPU install):

```bash
python scripts/fetch_data.py --workers 8
python -m boardlens.data build --max-broad 24000 --max-elite 24000 \
    --workers 4 --chunk-size 200 --val-every 40 --seed 1234

python -m boardlens.train --data data/processed/pretrain --out checkpoints/pretrain \
    --steps 4000 --batch-size 64 --lr 1e-3 --min-lr 5e-5 --warmup 150 \
    --val-every 250 --val-positions 512 --save-every 1000

python -m boardlens.train --data data/processed/finetune --out checkpoints/finetune \
    --init checkpoints/pretrain/final.pt \
    --steps 2000 --batch-size 64 --lr 2e-4 --min-lr 1e-5 --warmup 100 \
    --val-every 200 --val-positions 512 --save-every 500
```

### Results

<!-- RESULTS:START -->
_Training run in progress — metrics are filled in from the GitHub Actions artifacts when the run completes._
<!-- RESULTS:END -->

---

## Playing with the model

Once a checkpoint exists (either downloaded from the workflow artifacts or
trained locally), start the local web app:

```bash
python -m boardlens.server --model checkpoints/finetune/final.pt --port 8000
# open http://127.0.0.1:8000
```

The web UI lets you play as White or Black, switch between **Lookahead** and
**Pure LM** mode, tune temperature / search depth / search width, see the value
head's win-draw-loss estimate, the policy head's top moves, the engine's
candidate moves with their principal variations, and watch the model play
itself.

Terminal tools:

```bash
# analyse a position
python -m boardlens.cli analyze --model checkpoints/finetune/final.pt --moves e2e4 e7e5

# play a game in the terminal (SAN or UCI input; also: undo, hint, eval, quit)
python -m boardlens.cli play --model checkpoints/finetune/final.pt --color white

# engine vs engine
python -m boardlens.cli selfplay --model checkpoints/finetune/final.pt --games 2 --mode lookahead --temperature 0.5
```

### HTTP API

The server also exposes a small JSON API:

| Endpoint | Body | Returns |
|---|---|---|
| `GET /api/meta` | — | model config, parameter count, training step, dataset summary |
| `GET /api/health` | — | `{"ok": true}` |
| `POST /api/state` | `{"moves": ["e2e4", ...]}` | FEN, legal moves, SAN history, captured pieces, status |
| `POST /api/analyze` | `{"moves": [...], "top": 5}` | value head distribution + top policy moves |
| `POST /api/engine` | `{"moves": [...], "mode": "lookahead", "temperature": 0, "depth": 2, "width": 6}` | chosen move, top policy moves, scored candidates with principal variations, resulting state |

---

## Testing

```bash
python -m pytest -q tests        # or: python -m unittest discover -s tests
```

The test suite covers perft positions, castling / en passant / promotion edge
cases, SAN parsing and generation, repetition and draw rules, the tokenizer and
position packing, model causality and masking, an overfit sanity check, the data
pipeline on synthetic PGNs, the engine (`lm` and `lookahead`) and the HTTP API.

During development the rules engine and PGN ingestion were additionally diff-tested
against `python-chess` on 2,080 random real games (179,327 plies) with zero
mismatches; `python-chess` is not used anywhere in the production code.

---

## Limits & honest notes

* BoardLens is a tiny research-scale language model (1.24M parameters) trained
  for a short time on CPU. It learns real chess patterns — openings, recaptures,
  short tactics — but it is far from Stockfish-strength.
* The value head is trained on game outcomes, not engine evaluations, so its
  probabilities are coarse and reflect the level of the players in the data.
* Lookahead is shallow (2 plies) and wide (top-k moves), because the whole model
  is re-evaluated for each candidate. It is AlphaZero's recipe in miniature, not
  a deep search engine.
* No opening book, no endgame tablebases, no hand-written evaluation function.

## Data credits

* Game collections: [PGN Mentor](https://www.pgnmentor.com/files.html) (player
  archives compiled from tournament records).
* Built for the love of chess and small language models.

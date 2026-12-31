# BoardLens

**A chess engine that speaks in moves.** BoardLens is a chess engine built from
scratch — its own rules, its own tokenizer, and a small GPT language model trained
end-to-end on real tournament games. It does not use Stockfish, a chess library,
or any pre-trained model. At every position it simply predicts the next move,
one token at a time, and a value head estimates who is winning. For actual play
it wraps the model in a from-scratch look-ahead search (alpha-beta with
quiescence, iterative deepening and principal variations).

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
| `boardlens/engine.py` | Playing engine. **Pure LM** samples the policy distribution directly. **Lookahead** runs iterative-deepening alpha-beta search over policy + forcing candidates, scores leaves with the value head blended with a capture quiescence search (mate/draw detection inside the tree), caches network evaluations and returns a principal variation per root candidate. |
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

## Search: thinking before and after moving

The policy head alone is a statistical reflex: it predicts the next move in one
forward pass. The **Lookahead** mode adds real search on top of the model's two
heads, implemented from scratch in `boardlens/engine.py`:

* **Candidate moves from the LM.** At the root the top-`width` policy moves are
  joined by forcing moves (captures, checks, promotions) that the policy might
  under-rate. Inside the tree every node expands the top-`width` policy moves
  plus captures and promotions, and the last ply also scans for quiet mates.
* **Iterative-deepening alpha-beta (negamax).** The search deepens one ply at a
  time up to the selected depth (1–4, default 3), keeps the best result from the
  last completed depth and uses it to order the next iteration. Fail-soft
  alpha-beta windows prune weak root candidates cheaply; a wall-clock budget
  (6 s by default) stops deepening gracefully and never discards the last
  completed depth's result. Checkmate, stalemate and draw rules are detected
  inside the tree.
* **Capture-only quiescence search.** At the horizon, captures, recaptures and
  promotions are resolved past the nominal depth, and all evasions are searched
  when in check (a mate found there is scored). This stops the engine from
  grabbing a poisoned pawn or leaving a piece hanging.
* **Evaluation.** Leaf scores blend the LM value head (`win + 0.5·draw` from the
  side to move, positional judgement) with the quiescence material result using
  standard piece values (60% material / 40% LM value by default).
* **Efficiency.** Network evaluations are cached by `(zobrist, history)`, leaf
  evaluations skip the policy head, and search nodes use the last 16 history
  tokens instead of the root's 64 (validation showed almost no loss at 16).
* **Output.** Every root candidate gets a score, bound flag and principal
  variation, shown in the web UI and CLI.

The model still supplies the move priors and the positional judgement; the search
supplies calculation. On the 4-core CPU test machine a depth-3 search takes about
1.3 s and depth 4 about 5 s.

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
    --steps 11000 --batch-size 64 --lr 1e-3 --min-lr 5e-5 --warmup 150 \
    --val-every 250 --val-positions 512 --save-every 1000

python -m boardlens.train --data data/processed/finetune --out checkpoints/finetune \
    --init checkpoints/pretrain/final.pt \
    --steps 4500 --batch-size 64 --lr 2e-4 --min-lr 1e-5 --warmup 100 \
    --val-every 200 --val-positions 512 --save-every 500
```

### Results

<!-- RESULTS:START -->
Trained on GitHub's hosted `ubuntu-latest` runner (4 CPU cores, float32) in
[workflow run 52848867040](https://github.com/Aniket-Man/board-lens/actions/runs/52848867040):
1 h 39 min wall-clock including data download, dataset build, both training
stages, plotting and artifact upload.

**Data** (52 PGN Mentor collections, 139.5 MB, deduplicated with blake2b):

| Pool | Unique games built | Positions | Train / val positions | Avg legal moves | Median min Elo | Mean year |
|---|---|---|---|---|---|---|
| Broad (pre-train, 24k sampled) | 23,991 | 2,026,136 | 1,975,970 / 50,166 | 30.7 | 2330 | 2001 |
| Elite 2500+ (fine-tune, 24k sampled) | 23,997 | 2,152,033 | 2,098,265 / 53,768 | 30.3 | 2640 | 2014 |

**Training** (validation on 512 held-out positions from held-out games):

| Stage | Step | Val loss | Policy loss | Policy top-1 | Policy top-3 | Value acc | Perplexity |
|---|---|---|---|---|---|---|---|
| Pre-train, random init | 0 | 3.611 | 3.335 | 3.7% | 11.3% | 35.2% | 28.1 |
| Pre-train, best checkpoint | 7,500 | **3.086** | 2.815 | 21.1% | 38.1% | 40.8% | 16.7 |
| Pre-train, final (60-min budget) | 8,098 | 3.089 | 2.818 | 21.3% | 38.1% | 36.7% | 16.7 |
| Fine-tune, starting point on elite val | 0 | 3.103 | 2.824 | 19.5% | 38.5% | 35.4% | 16.8 |
| Fine-tune, best checkpoint | 3,800 | **3.048** | 2.775 | 20.7% | 40.2% | 39.1% | 16.0 |
| Fine-tune, final | 4,500 | 3.051 | 2.778 | 20.3% | 40.0% | 39.6% | 16.1 |

Pre-training stopped gracefully at step 8,098 when its 60-minute wall-clock
budget ran out (the runner's CPU had no AVX512-BF16, so it ran float32 at
~145 examples/s); fine-tuning completed all 4,500 steps in 33 min. For
reference, a uniform distribution over the ~30 legal moves has a loss of ~3.4
and perplexity ~30.

**What the model predicts** (fine-tuned `best.pt`, greedy policy):

| Position | Model's top policy moves |
|---|---|
| Start position | 1. e4 — 45.9%, 2. d4 — 34.1%, 3. Nf3 — 11.0%, 4. c4 — 6.7%, 5. b3 — 0.6% |
| After 1. e4 e5 | 1. Nf3 — 92.4%, 2. Nc3 — 2.4%, 3. Bc4 — 1.5%, 4. d4 — 0.9%, 5. Ne2 — 0.6% |

**Sample self-play game** (from the earlier 2-ply lookahead build: width 6, depth 2, temperature 0.3, seed 3):

```
1. Nf3 b6 2. g3 e6 3. c4 d5 4. d3 Ne7 5. Nc3 Ba6 6. a3 Nbc6 7. Bf4 dxc4
8. e3 Nf5 9. Bd6 Bxd6 10. Bg2 O-O 11. O-O h6 12. b4 Bb5 13. Qa4 a5
14. Qc2 Ba6 15. Rad1 a4 16. Ra1 Bb5 17. Nd4 Nfxd4 18. Ne2 Nxe2+ 19. Kh1
Nxg3+ 20. fxg3 Qf6
```

![Training curves](reports/training_curves.svg)

The trained checkpoints are uploaded by the workflow as the `boardlens-pretrain`
and `boardlens-model` artifacts (not committed to git — download them with
`gh run download <run-id> -n boardlens-model -D checkpoints/finetune`).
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
**Pure LM** mode, tune temperature / search depth (1–4, default 3) / search
width, see the value head's win-draw-loss estimate, the policy head's top moves,
the engine's candidate moves with their scores, depth reached and principal
variations, and watch the model play itself.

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
| `POST /api/engine` | `{"moves": [...], "mode": "lookahead", "temperature": 0, "depth": 3, "width": 6}` (optional `time_limit_ms`, default 6000; depth clamped to 1–4, width to 1–16) | chosen move, top policy moves, search stats, scored candidates with principal variations, resulting state |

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
* Lookahead is still a small search: 3–4 plies plus a capture-only quiescence
  search, with the top-`width` policy moves plus up to four forcing extras per
  node, because the whole language model is re-evaluated on CPU for every
  expanded node. It is tactically much sharper than raw policy sampling (it
  finds mates, escapes and recaptures) but nowhere near a serious engine — the
  1.24M-parameter model's positional judgement is coarse and it misses long-term
  plans.
* Leaf evaluation is not purely learned: it blends the value head with a
  hand-written material term (standard 1/3/3/5/9 piece values) resolved by the
  quiescence search. There is still no opening book and no endgame tablebase.

## Data credits

* Game collections: [PGN Mentor](https://www.pgnmentor.com/files.html) (player
  archives compiled from tournament records).
* Built for the love of chess and small language models.

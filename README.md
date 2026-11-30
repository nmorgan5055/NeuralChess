# NeuralChess

The goal is to make a neural net to play chess against.

NeuralChess is an AlphaZero-style chess engine written in PyTorch:

* **Network** (`neuralchess/model.py`): a residual CNN (with squeeze-and-excitation) that reads the
  board and outputs a **policy** (a probability over 4672 move slots) and a **value** (expected result in [-1, 1]).
* **Search** (`neuralchess/mcts.py`): PUCT Monte-Carlo Tree Search guided by the network. Many games
  are searched in lock-step so position evaluations are batched.
* **Learning** (`neuralchess/train.py`):
  * *Supervised*: imitate moves from human games (PGN). This is the fastest way to a decent player.
  * *Self-play reinforcement learning*: the network plays itself with MCTS, then learns to predict
    the search's move choices and the game outcomes. It repeats this loop and improves with no human data.
* **Play** (`neuralchess/play.py`): an interactive terminal game, or a UCI engine for any chess GUI.

## Setup

```bash
pip install -r requirements.txt     # torch, python-chess, numpy (+ zstandard for .pgn.zst)
python -m pytest tests              # sanity checks
```

A GPU (CUDA or Apple MPS) is detected automatically and makes training much faster. A CPU works,
just slowly.

## Recommended recipe

### 1. Bootstrap from human games (hours, not weeks)

Download a monthly dump from <https://database.lichess.org> (any `.pgn.zst` file), then:

```bash
python -m neuralchess prepare-pgn lichess_db_standard_rated_2015-01.pgn.zst \
       --out data/pgn --min-elo 1800 --max-games 200000
python -m neuralchess train-supervised --data data/pgn --model models/latest.pt --epochs 2
```

A 6x64 network trained on a few million positions plays recognisable, reasonable chess.
For a stronger net, use more data and a bigger model (`--blocks 10 --channels 128`).

### 2. Improve with self-play

```bash
python -m neuralchess selfplay --model models/latest.pt --iterations 200 --games 64 --sims 200
```

Each iteration plays `--games` games at the same time, stores them in `runs/selfplay/games/`,
trains for `--train-steps` minibatches on a replay buffer, and overwrites `models/latest.pt`.
Every `--eval-every` iterations it saves a snapshot to `runs/selfplay/checkpoints/` and plays
a quick match against a random mover. Metrics go to `runs/selfplay/log.jsonl`. It resumes
automatically if restarted.

You can also run self-play from scratch with no step 1. It learns the game from zero, but on
consumer hardware that takes a long time to get good.

### 3. Measure progress

```bash
python -m neuralchess match --a models/latest.pt --b runs/selfplay/checkpoints/iter_00009.pt --games 40
python -m neuralchess match --a models/latest.pt            # vs a random mover
```

## Play against it

```bash
python -m neuralchess play --model models/latest.pt --color white --sims 800
```

Enter moves as SAN (`e4`, `Nf3`, `O-O`) or UCI (`e2e4`). `undo` takes back a move pair.

### In a chess GUI

Point a UCI GUI (Arena, Cute Chess, BanksiaGUI, En Croissant, or lichess-bot) at this command:

```bash
python -m neuralchess uci --model models/latest.pt --sims 800
```

It supports `go nodes`, `go movetime` and clock-based time management.

## How it works

| Piece | Details |
|---|---|
| Input | 19 planes of 8x8: our/their 6 piece types, 4 castling rights, en passant, 50-move counter, repetition. The board is always mirrored so the side to move looks like White. |
| Policy | 73 move types per from-square: 56 queen-style (8 directions x 7 distances), 8 knight jumps, 9 underpromotions |
| Loss | cross-entropy(policy, MCTS visits) + MSE(value, game result), AdamW |
| Search | PUCT with first-play-urgency reduction, Dirichlet noise at the root during self-play, subtree reuse |
| Self-play | temperature 1 for the first 30 plies, then greedy; games over `--max-plies` are adjudicated by material |

## Tips

* Speed is the main limit. More `--games` means bigger network batches and better hardware use.
  Fewer `--sims` gives faster but noisier training targets.
* Self-play training from random weights mostly produces long, aimless draws at first. Material
  adjudication (`--max-plies`) and supervised bootstrapping both help a lot.
* Keep a model's `--blocks/--channels` fixed for its lifetime. They are stored in the checkpoint.

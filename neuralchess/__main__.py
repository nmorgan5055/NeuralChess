"""Command-line interface: ``python -m neuralchess <command> --help``."""
from __future__ import annotations

import argparse
import glob

from .model import NetConfig


def main(argv=None):
    p = argparse.ArgumentParser(prog="neuralchess", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def net_args(sp):
        sp.add_argument("--blocks", type=int, default=6, help="residual blocks (new models only)")
        sp.add_argument("--channels", type=int, default=64, help="channels (new models only)")
        sp.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")

    sp = sub.add_parser("prepare-pgn", help="convert PGN games (.pgn or .pgn.zst) into training shards")
    sp.add_argument("pgn", nargs="+")
    sp.add_argument("--out", default="data/pgn")
    sp.add_argument("--min-elo", type=int, default=1800)
    sp.add_argument("--max-games", type=int, default=None)
    sp.add_argument("--shard-size", type=int, default=100_000)

    sp = sub.add_parser("train-supervised", help="train on prepared PGN shards (imitation learning)")
    sp.add_argument("--data", default="data/pgn")
    sp.add_argument("--model", default="models/latest.pt")
    sp.add_argument("--epochs", type=int, default=2)
    sp.add_argument("--batch-size", type=int, default=256)
    sp.add_argument("--lr", type=float, default=2e-3)
    sp.add_argument("--capacity", type=int, default=2_000_000, help="max positions held in memory")
    net_args(sp)

    sp = sub.add_parser("selfplay", help="AlphaZero-style reinforcement learning by self-play")
    sp.add_argument("--model", default="models/latest.pt")
    sp.add_argument("--out", default="runs/selfplay")
    sp.add_argument("--iterations", type=int, default=100)
    sp.add_argument("--games", type=int, default=32, help="concurrent self-play games per iteration")
    sp.add_argument("--sims", type=int, default=100, help="MCTS simulations per move")
    sp.add_argument("--buffer", type=int, default=200_000)
    sp.add_argument("--train-steps", type=int, default=200)
    sp.add_argument("--batch-size", type=int, default=256)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--max-plies", type=int, default=300)
    sp.add_argument("--eval-every", type=int, default=5)
    net_args(sp)

    sp = sub.add_parser("play", help="play against the network in the terminal")
    sp.add_argument("--model", default="models/latest.pt")
    sp.add_argument("--sims", type=int, default=400)
    sp.add_argument("--color", default="white", choices=["white", "black"])
    sp.add_argument("--device", default="cpu")

    sp = sub.add_parser("uci", help="run as a UCI engine for chess GUIs")
    sp.add_argument("--model", default="models/latest.pt")
    sp.add_argument("--sims", type=int, default=400)
    sp.add_argument("--device", default="cpu")

    sp = sub.add_parser("match", help="pit two checkpoints against each other (omit --b for a random mover)")
    sp.add_argument("--a", required=True)
    sp.add_argument("--b", default=None)
    sp.add_argument("--games", type=int, default=20)
    sp.add_argument("--sims", type=int, default=50)
    sp.add_argument("--device", default=None)

    a = p.parse_args(argv)
    cfg = NetConfig(a.blocks, a.channels) if hasattr(a, "blocks") else None

    if a.cmd == "prepare-pgn":
        from .data import pgn_to_shards
        paths = [f for pat in a.pgn for f in (glob.glob(pat) or [pat])]
        pgn_to_shards(paths, a.out, a.shard_size, a.min_elo, a.max_games)
    elif a.cmd == "train-supervised":
        from .train import train_supervised
        _ensure_dir(a.model)
        train_supervised(a.data, a.model, a.epochs, a.batch_size, a.lr, a.capacity, cfg, a.device)
    elif a.cmd == "selfplay":
        from .train import train_selfplay
        _ensure_dir(a.model)
        train_selfplay(a.model, a.out, a.iterations, a.games, a.sims, a.buffer, a.train_steps,
                       a.batch_size, a.lr, a.max_plies, a.eval_every, net_cfg=cfg, device=a.device)
    elif a.cmd == "play":
        from .play import play_terminal
        play_terminal(_existing(a.model), a.sims, a.color, a.device)
    elif a.cmd == "uci":
        from .play import uci_loop
        uci_loop(_existing(a.model), a.sims, a.device)
    elif a.cmd == "match":
        from .train import run_match
        w, d, l = run_match(a.a, a.b, a.games, a.sims, a.device)
        print(f"{a.a} vs {a.b or 'random'}: +{w} ={d} -{l}  (score {(w + d / 2) / (w + d + l):.1%})")


def _ensure_dir(path):
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def _existing(path):
    import os
    import sys
    if path and os.path.exists(path):
        return path
    print(f"warning: {path} not found - using an untrained network", file=sys.stderr)
    return None


if __name__ == "__main__":
    main()

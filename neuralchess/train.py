"""Training loops: supervised (from PGN shards) and AlphaZero-style self-play."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import SampleBuffer
from .mcts import MCTSConfig
from .model import ChessNet, NetConfig, load_checkpoint, save_checkpoint
from .selfplay import SelfPlayConfig, play_match, self_play


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_or_create(path: str | None, device: str, net_cfg: NetConfig | None = None, lr: float = 1e-3,
                   weight_decay: float = 1e-4):
    if path and os.path.exists(path):
        model, ckpt = load_checkpoint(path, device)
        step = ckpt.get("step", 0)
    else:
        model, ckpt, step = ChessNet(net_cfg).to(device), None, 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if ckpt and ckpt.get("optimizer"):
        try:
            opt.load_state_dict(ckpt["optimizer"])
            for g in opt.param_groups:
                g["lr"] = lr
        except ValueError:
            pass
    return model, opt, step


def train_step(model, opt, batch, device, value_weight: float = 1.0):
    x, pi, z = (t.to(device) for t in batch)
    model.train()
    logits, v = model(x)
    policy_loss = -(pi * F.log_softmax(logits, dim=1)).sum(1).mean()
    value_loss = F.mse_loss(v, z)
    loss = policy_loss + value_weight * value_loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    return policy_loss.item(), value_loss.item()


def train_supervised(data_dir: str, model_path: str, epochs: int = 1, batch_size: int = 256,
                     lr: float = 1e-3, capacity: int = 2_000_000, net_cfg: NetConfig | None = None,
                     device: str | None = None, log=print):
    device = device or default_device()
    model, opt, step = load_or_create(model_path, device, net_cfg, lr)
    buf = SampleBuffer.from_dir(data_dir, capacity)
    log(f"Loaded {len(buf)} positions from {data_dir}; training on {device}")
    rng = np.random.default_rng()
    steps_per_epoch = len(buf) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * steps_per_epoch))
    for epoch in range(epochs):
        t0, pl_sum, vl_sum, k = time.time(), 0.0, 0.0, 0
        for batch in buf.iter_epoch(batch_size, rng):
            pl, vl = train_step(model, opt, batch, device)
            sched.step()
            pl_sum, vl_sum, k, step = pl_sum + pl, vl_sum + vl, k + 1, step + 1
            if k % 200 == 0:
                log(f"  epoch {epoch + 1} step {k}/{steps_per_epoch}  policy {pl_sum / k:.3f}  value {vl_sum / k:.3f}")
        log(f"epoch {epoch + 1}: policy {pl_sum / max(k, 1):.3f}  value {vl_sum / max(k, 1):.3f}  "
            f"({time.time() - t0:.0f}s)")
        save_checkpoint(model_path, model, opt, step=step)
    return model


def train_selfplay(model_path: str, out_dir: str = "runs/selfplay", iterations: int = 100,
                   games_per_iter: int = 32, simulations: int = 100, buffer_size: int = 200_000,
                   train_steps: int = 200, batch_size: int = 256, lr: float = 1e-3,
                   max_plies: int = 300, eval_every: int = 5, eval_games: int = 20,
                   net_cfg: NetConfig | None = None, device: str | None = None, log=print):
    """The AlphaZero loop: self-play -> store samples -> train -> repeat."""
    device = device or default_device()
    data_dir = os.path.join(out_dir, "games")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    model, opt, step = load_or_create(model_path, device, net_cfg, lr)
    buf = SampleBuffer.from_dir(data_dir, buffer_size)
    log(f"Device {device}; model {sum(p.numel() for p in model.parameters()):,} params; "
        f"replay buffer has {len(buf)} positions")
    mcts_cfg = MCTSConfig(simulations=simulations)
    sp_cfg = SelfPlayConfig(games=games_per_iter, max_plies=max_plies)
    rng = np.random.default_rng()
    start_iter = len([f for f in os.listdir(data_dir) if f.endswith(".npz")])
    log_path = os.path.join(out_dir, "log.jsonl")

    for it in range(start_iter, start_iter + iterations):
        samples, stats = self_play(model, mcts_cfg, sp_cfg, device, rng)
        shard = SampleBuffer(len(samples))
        shard.add_many(samples)
        shard.save(os.path.join(data_dir, f"iter_{it:05d}.npz"))
        buf.add_many(samples)
        log(f"[iter {it}] self-play: {stats['games']} games, {stats['positions']} positions, "
            f"W/D/L(white) {stats['white_wins']}/{stats['draws']}/{stats['black_wins']}, "
            f"avg {stats['avg_plies']:.0f} plies, {stats['seconds']:.0f}s")

        t0, pl_sum, vl_sum = time.time(), 0.0, 0.0
        for _ in range(train_steps):
            pl, vl = train_step(model, opt, buf.sample(batch_size, rng), device)
            pl_sum += pl
            vl_sum += vl
            step += 1
        stats.update(iteration=it, step=step, policy_loss=pl_sum / train_steps,
                     value_loss=vl_sum / train_steps, buffer=len(buf))
        log(f"[iter {it}] train: {train_steps} steps, policy {stats['policy_loss']:.3f}, "
            f"value {stats['value_loss']:.3f} ({time.time() - t0:.0f}s)")
        save_checkpoint(model_path, model, opt, step=step)

        if eval_every and (it + 1) % eval_every == 0:
            snap = os.path.join(ckpt_dir, f"iter_{it:05d}.pt")
            save_checkpoint(snap, model, step=step)
            w, d, l = play_match(model, None, eval_games, simulations=max(16, simulations // 4),
                                 device=device, rng=rng)
            stats["vs_random"] = [w, d, l]
            log(f"[iter {it}] vs random mover: +{w} ={d} -{l}")
        with open(log_path, "a") as f:
            f.write(json.dumps(stats) + "\n")
    return model


def run_match(path_a: str, path_b: str | None, games: int, simulations: int, device: str | None = None):
    device = device or default_device()
    a, _ = load_checkpoint(path_a, device)
    b = load_checkpoint(path_b, device)[0] if path_b else None
    return play_match(a, b, games, simulations, device)

"""Policy/value residual network (AlphaZero-style, scaled down for CPU)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NUM_PLANES, POLICY_SIZE


@dataclass
class NetConfig:
    blocks: int = 6
    channels: int = 64


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        # Squeeze-and-excitation: cheap global context.
        self.se1 = nn.Linear(c, c // 4)
        self.se2 = nn.Linear(c // 4, 2 * c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        s = F.relu(self.se1(y.mean((2, 3))))
        w, b = self.se2(s).chunk(2, dim=1)
        y = y * torch.sigmoid(w)[..., None, None] + b[..., None, None]
        return F.relu(x + y)


class ChessNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg or NetConfig()
        c = self.cfg.channels
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(self.cfg.blocks)])
        # Policy head: 73 move planes per square -> flattened (square-major) logits.
        self.policy_head = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, 73, 1))
        self.value_head = nn.Sequential(
            nn.Conv2d(c, 8, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(),
            nn.Linear(8 * 64, 128), nn.ReLU(), nn.Linear(128, 1), nn.Tanh())

    def forward(self, x):
        h = self.body(self.stem(x))
        # (B, 73, 8, 8) -> (B, 64, 73) -> (B, 4672) so index = square * 73 + plane
        p = self.policy_head(h).flatten(2).transpose(1, 2).reshape(x.shape[0], POLICY_SIZE)
        v = self.value_head(h).squeeze(1)
        return p, v


def save_checkpoint(path, model: ChessNet, optimizer=None, **extra):
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer else None, **extra}, path)


def load_checkpoint(path, device="cpu") -> tuple[ChessNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ChessNet(NetConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt

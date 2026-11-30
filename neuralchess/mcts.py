"""Batched PUCT Monte-Carlo Tree Search.

Many independent trees (one per game) are searched in lock-step so that leaf
evaluations can be batched through the network - the main throughput lever on
both CPU and GPU.

Values are always from the perspective of the player to move at that node.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import chess
import numpy as np
import torch

from .encoding import encode_board, legal_move_indices


@dataclass
class MCTSConfig:
    simulations: int = 200
    c_puct: float = 2.0
    dirichlet_alpha: float = 0.3
    dirichlet_frac: float = 0.25
    fpu_reduction: float = 0.2  # first-play urgency: unvisited children assumed slightly worse than parent


class Node:
    __slots__ = ("prior", "visits", "value_sum", "children", "moves", "terminal_value")

    def __init__(self, prior: float):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: list[Node] | None = None
        self.moves: list[chess.Move] | None = None
        self.terminal_value: float | None = None

    @property
    def expanded(self) -> bool:
        return self.children is not None

    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


def terminal_value(board: chess.Board) -> float | None:
    """Value for the side to move if the game is over, else None."""
    if board.is_checkmate():
        return -1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.halfmove_clock >= 100 or board.is_repetition(3)):
        return 0.0
    return None


class BatchedMCTS:
    def __init__(self, model: torch.nn.Module, cfg: MCTSConfig, device: str = "cpu"):
        self.model = model
        self.cfg = cfg
        self.device = device

    @torch.inference_mode()
    def evaluate(self, boards: list[chess.Board]):
        """Return (list of legal-move priors, values) for non-terminal boards."""
        x = torch.from_numpy(np.stack([encode_board(b) for b in boards])).to(self.device)
        self.model.eval()
        logits, values = self.model(x)
        logits = logits.float().cpu().numpy()
        values = values.float().cpu().numpy()
        out = []
        for i, b in enumerate(boards):
            moves, idx = legal_move_indices(b)
            l = logits[i, idx]
            p = np.exp(l - l.max())
            out.append((moves, p / p.sum()))
        return out, values

    def _expand(self, node: Node, moves, priors):
        node.moves = moves
        node.children = [Node(float(p)) for p in priors]

    def _select_child(self, node: Node) -> int:
        cfg = self.cfg
        sqrt_n = math.sqrt(max(node.visits, 1))
        visited_prior = sum(c.prior for c in node.children if c.visits)
        fpu = node.q() - cfg.fpu_reduction * math.sqrt(visited_prior)
        best, best_score = 0, -1e9
        for i, c in enumerate(node.children):
            # child.q() is from the child's (opponent's) perspective -> negate
            q = -c.q() if c.visits else fpu
            score = q + cfg.c_puct * c.prior * sqrt_n / (1 + c.visits)
            if score > best_score:
                best, best_score = i, score
        return best

    def _add_noise(self, node: Node, rng: np.random.Generator):
        noise = rng.dirichlet([self.cfg.dirichlet_alpha] * len(node.children))
        f = self.cfg.dirichlet_frac
        for c, n in zip(node.children, noise):
            c.prior = (1 - f) * c.prior + f * n

    def search(self, boards: list[chess.Board], roots: list[Node] | None = None,
               add_noise: bool = False, simulations: int | None = None,
               rng: np.random.Generator | None = None, deadline: float | None = None) -> list[Node]:
        """Run MCTS from each board. Returns the root nodes (visit counts = policy)."""
        import time
        rng = rng or np.random.default_rng()
        sims = simulations or self.cfg.simulations
        roots = roots or [Node(1.0) for _ in boards]

        # Expand roots first.
        need = [i for i, r in enumerate(roots) if not r.expanded]
        if need:
            evals, values = self.evaluate([boards[i] for i in need])
            for (moves, pri), i in zip(evals, need):
                self._expand(roots[i], moves, pri)
        if add_noise:
            for r in roots:
                if r.children:
                    self._add_noise(r, rng)

        for _ in range(sims):
            if deadline is not None and time.monotonic() > deadline:
                break
            pending = []  # (path, board) needing network eval
            for root, board in zip(roots, boards):
                if not root.children:
                    continue
                # Only moves since the last capture/pawn move matter for repetition detection.
                b = board.copy(stack=min(board.halfmove_clock, len(board.move_stack)))
                node, path = root, [root]
                while node.expanded and node.terminal_value is None:
                    i = self._select_child(node)
                    b.push(node.moves[i])
                    node = node.children[i]
                    path.append(node)
                    if not node.expanded and node.terminal_value is None:
                        node.terminal_value = terminal_value(b)
                if node.terminal_value is not None:
                    self._backup(path, node.terminal_value)
                else:
                    pending.append((path, b))
            if not pending:
                continue
            evals, values = self.evaluate([b for _, b in pending])
            for (path, _), (moves, pri), v in zip(pending, evals, values):
                self._expand(path[-1], moves, pri)
                self._backup(path, float(v))
        return roots

    @staticmethod
    def _backup(path: list[Node], value: float):
        for node in reversed(path):
            node.visits += 1
            node.value_sum += value
            value = -value


def visit_distribution(root: Node) -> np.ndarray:
    v = np.array([c.visits for c in root.children], dtype=np.float64)
    return v / v.sum() if v.sum() > 0 else np.full(len(v), 1.0 / len(v))


def choose_move(root: Node, temperature: float, rng: np.random.Generator) -> int:
    visits = np.array([c.visits for c in root.children], dtype=np.float64)
    if temperature <= 1e-3 or visits.sum() == 0:
        if visits.sum() == 0:
            return int(np.argmax([c.prior for c in root.children]))
        return int(np.argmax(visits))
    p = visits ** (1.0 / temperature)
    return int(rng.choice(len(p), p=p / p.sum()))

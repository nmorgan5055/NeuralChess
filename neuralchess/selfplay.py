"""Self-play game generation and model-vs-model matches."""
from __future__ import annotations

import time
from dataclasses import dataclass

import chess
import numpy as np

from .encoding import encode_board, move_to_index
from .mcts import BatchedMCTS, MCTSConfig, Node, choose_move, terminal_value, visit_distribution

_PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_balance(board: chess.Board) -> int:
    """Material of White minus Black."""
    return sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
               for p, v in _PIECE_VALUES.items())


@dataclass
class SelfPlayConfig:
    games: int = 32               # games played concurrently (= network batch size)
    temperature_plies: int = 30   # sample proportionally to visits for the first N plies, then play best
    max_plies: int = 300          # adjudicate games that run longer than this
    adjudicate_material: int = 3  # at max_plies, a lead of >= this many pawns counts as a win (0 = always draw)


def _final_result(board: chess.Board, cfg: SelfPlayConfig) -> float | None:
    """Result from White's perspective, or None if the game continues."""
    v = terminal_value(board)
    if v is not None:
        return v if board.turn == chess.WHITE else -v
    if board.ply() >= cfg.max_plies:
        if cfg.adjudicate_material:
            m = material_balance(board)
            if abs(m) >= cfg.adjudicate_material:
                return 1.0 if m > 0 else -1.0
        return 0.0
    return None


def self_play(model, mcts_cfg: MCTSConfig, sp_cfg: SelfPlayConfig, device="cpu",
              rng: np.random.Generator | None = None, log=print):
    """Play ``sp_cfg.games`` games concurrently. Returns (samples, stats)."""
    rng = rng or np.random.default_rng()
    mcts = BatchedMCTS(model, mcts_cfg, device)
    n = sp_cfg.games
    boards = [chess.Board() for _ in range(n)]
    roots: list[Node | None] = [None] * n
    history: list[list] = [[] for _ in range(n)]
    results: list[float | None] = [None] * n
    t0 = time.time()

    while True:
        active = [g for g in range(n) if results[g] is None]
        if not active:
            break
        searched = mcts.search([boards[g] for g in active],
                               roots=[roots[g] or Node(1.0) for g in active],
                               add_noise=True, rng=rng)
        for g, root in zip(active, searched):
            b = boards[g]
            dist = visit_distribution(root)
            idx = np.array([move_to_index(m, b.turn) for m in root.moves])
            history[g].append((encode_board(b), idx, dist, b.turn))
            temp = 1.0 if b.ply() < sp_cfg.temperature_plies else 0.0
            i = choose_move(root, temp, rng)
            b.push(root.moves[i])
            roots[g] = root.children[i]  # reuse the subtree
            results[g] = _final_result(b, sp_cfg)

    samples = []
    for g in range(n):
        for planes, idx, dist, turn in history[g]:
            z = results[g] if turn == chess.WHITE else -results[g]
            samples.append((planes, idx, dist, z))
    stats = {
        "games": n,
        "positions": len(samples),
        "white_wins": sum(r == 1.0 for r in results),
        "black_wins": sum(r == -1.0 for r in results),
        "draws": sum(r == 0.0 for r in results),
        "avg_plies": float(np.mean([len(h) for h in history])),
        "seconds": time.time() - t0,
    }
    return samples, stats


def play_match(model_a, model_b, games: int, simulations: int, device="cpu",
               max_plies: int = 300, rng: np.random.Generator | None = None,
               random_opening_plies: int = 2):
    """Play ``games`` games between two models (model_b=None means a uniformly
    random mover), alternating colours. Returns (wins, draws, losses) for model_a.

    A few random opening plies give the otherwise deterministic games variety."""
    rng = rng or np.random.default_rng()
    cfg = MCTSConfig(simulations=simulations)
    engines = [BatchedMCTS(model_a, cfg, device), BatchedMCTS(model_b, cfg, device) if model_b else None]
    boards = []
    for _ in range(games):
        b = chess.Board()
        for _ in range(random_opening_plies):
            moves = list(b.legal_moves)
            b.push(moves[rng.integers(len(moves))])
        boards.append(b)
    a_is_white = [g % 2 == 0 for g in range(games)]
    results: list[float | None] = [None] * games
    sp = SelfPlayConfig(max_plies=max_plies, adjudicate_material=0)

    while any(r is None for r in results):
        for side in (0, 1):  # 0 = model_a to move, 1 = model_b to move
            todo = [g for g in range(games) if results[g] is None
                    and ((boards[g].turn == chess.WHITE) == (a_is_white[g] == (side == 0)))]
            if not todo:
                continue
            eng = engines[side]
            if eng is None:
                picks = [list(boards[g].legal_moves) for g in todo]
                moves = [m[rng.integers(len(m))] for m in picks]
            else:
                roots = eng.search([boards[g] for g in todo])
                moves = [r.moves[choose_move(r, 0.0, rng)] for r in roots]
            for g, m in zip(todo, moves):
                boards[g].push(m)
                results[g] = _final_result(boards[g], sp)

    w = d = l = 0
    for g, r in enumerate(results):
        r = r if a_is_white[g] else -r
        w += r > 0
        d += r == 0
        l += r < 0
    return w, d, l

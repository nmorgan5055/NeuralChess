"""Training-sample storage.

A sample is (planes, sparse policy target, value target). Policies are stored
sparsely as up to MAX_MOVES (index, probability) pairs because the dense
4672-vector is ~99% zeros.
"""
from __future__ import annotations

import glob
import io
import os
from collections import deque

import chess
import chess.pgn
import numpy as np
import torch

from .encoding import NUM_PLANES, POLICY_SIZE, encode_board, move_to_index

MAX_MOVES = 256  # > 218, the maximum number of legal moves in any chess position


class SampleBuffer:
    """Fixed-capacity FIFO replay buffer backed by numpy arrays."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.planes = np.zeros((capacity, NUM_PLANES, 8, 8), dtype=np.uint8)
        self.halfmove = np.zeros(capacity, dtype=np.float16)  # plane 17 is the only non-binary plane
        self.pol_idx = np.full((capacity, MAX_MOVES), -1, dtype=np.int16)
        self.pol_p = np.zeros((capacity, MAX_MOVES), dtype=np.float16)
        self.value = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def __len__(self):
        return self.size

    def add(self, planes: np.ndarray, idx: np.ndarray, probs: np.ndarray, value: float):
        i = self.ptr
        self.planes[i] = planes > 0
        self.halfmove[i] = planes[17, 0, 0]
        n = len(idx)
        self.pol_idx[i] = -1
        self.pol_p[i] = 0
        self.pol_idx[i, :n] = idx
        self.pol_p[i, :n] = probs
        self.value[i] = value
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_many(self, samples):
        for s in samples:
            self.add(*s)

    def _batch(self, ids: np.ndarray):
        x = self.planes[ids].astype(np.float32)
        x[:, 17] = self.halfmove[ids].astype(np.float32)[:, None, None]
        pi = np.zeros((len(ids), POLICY_SIZE), dtype=np.float32)
        idx = self.pol_idx[ids].astype(np.int64)
        p = self.pol_p[ids].astype(np.float32)
        rows = np.repeat(np.arange(len(ids)), MAX_MOVES).reshape(len(ids), MAX_MOVES)
        mask = idx >= 0
        pi[rows[mask], idx[mask]] = p[mask]
        return torch.from_numpy(x), torch.from_numpy(pi), torch.from_numpy(self.value[ids])

    def sample(self, batch_size: int, rng: np.random.Generator):
        return self._batch(rng.integers(0, self.size, size=batch_size))

    def iter_epoch(self, batch_size: int, rng: np.random.Generator):
        order = rng.permutation(self.size)
        for s in range(0, self.size - batch_size + 1, batch_size):
            yield self._batch(order[s:s + batch_size])

    # -- persistence ---------------------------------------------------------
    def save(self, path: str):
        n = self.size
        np.savez_compressed(path, planes=self.planes[:n], halfmove=self.halfmove[:n], pol_idx=self.pol_idx[:n],
                            pol_p=self.pol_p[:n], value=self.value[:n])

    def load_file(self, path: str):
        d = np.load(path)
        n = len(d["value"])
        sl = slice(max(0, n - self.capacity), n)
        n = sl.stop - sl.start
        ids = (self.ptr + np.arange(n)) % self.capacity
        self.planes[ids] = d["planes"][sl]
        self.halfmove[ids] = d["halfmove"][sl]
        self.pol_idx[ids] = d["pol_idx"][sl]
        self.pol_p[ids] = d["pol_p"][sl]
        self.value[ids] = d["value"][sl]
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    @classmethod
    def from_dir(cls, directory: str, capacity: int, newest: bool = True) -> "SampleBuffer":
        buf = cls(capacity)
        files = sorted(glob.glob(os.path.join(directory, "*.npz")), key=os.path.getmtime)
        # Load newest files that fit (in chronological order so newest wins the FIFO).
        total, chosen = 0, []
        for f in reversed(files):
            chosen.append(f)
            total += len(np.load(f)["value"])
            if total >= capacity:
                break
        for f in reversed(chosen):
            buf.load_file(f)
        return buf


# ---------------------------------------------------------------------------
# Supervised data from PGN files (e.g. the Lichess database, https://database.lichess.org)
# ---------------------------------------------------------------------------

def _open_pgn(path: str):
    if path.endswith(".zst"):
        import zstandard  # optional dependency
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")),
                                encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


_RESULT = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def pgn_to_shards(pgn_paths: list[str], out_dir: str, shard_size: int = 100_000,
                  min_elo: int = 0, max_games: int | None = None, skip_plies: int = 0,
                  log=print) -> int:
    """Convert PGN games into .npz shards of (position, played move, game result)."""
    os.makedirs(out_dir, exist_ok=True)
    buf = SampleBuffer(shard_size)
    games = shards = positions = 0

    def flush():
        nonlocal shards, buf
        if len(buf):
            buf.save(os.path.join(out_dir, f"pgn_{shards:05d}.npz"))
            shards += 1
            buf = SampleBuffer(shard_size)

    for path in pgn_paths:
        with _open_pgn(path) as fh:
            while max_games is None or games < max_games:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                h = game.headers
                result = _RESULT.get(h.get("Result", "*"))
                if result is None:
                    continue
                try:
                    elos = int(h.get("WhiteElo", 0)), int(h.get("BlackElo", 0))
                except ValueError:
                    elos = (0, 0)
                if min(elos) < min_elo:
                    continue
                if "Variant" in h and h["Variant"].lower() != "standard":
                    continue
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    if ply >= skip_plies:
                        z = result if board.turn == chess.WHITE else -result
                        buf.add(encode_board(board), np.array([move_to_index(move, board.turn)]),
                                np.array([1.0]), z)
                        positions += 1
                        if len(buf) == shard_size:
                            flush()
                    board.push(move)
                games += 1
                if games % 1000 == 0:
                    log(f"  {games} games, {positions} positions")
    flush()
    log(f"Wrote {positions} positions from {games} games into {shards} shard(s) in {out_dir}")
    return positions

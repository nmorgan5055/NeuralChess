"""Board and move encodings.

Everything is encoded from the perspective of the side to move: when Black is
to move the board is mirrored (``board.mirror()``) so the network always "plays
White". This halves what the network has to learn.

Input: ``NUM_PLANES`` x 8 x 8 float planes.
Policy: AlphaZero-style 73 move-type planes per from-square (8*8*73 = 4672).
  * 56 "queen" moves: 8 directions x 7 distances (also covers queen promotions)
  * 8 knight moves
  * 9 underpromotions: 3 directions (capture left, push, capture right) x {N, B, R}
"""
from __future__ import annotations

import chess
import numpy as np

NUM_PLANES = 19
POLICY_SIZE = 64 * 73

# (file delta, rank delta)
_QUEEN_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
_KNIGHT_DELTAS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
_UNDERPROMOS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

_PIECE_ORDER = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def _move_plane(from_sq: int, to_sq: int, promotion: int | None) -> int:
    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
    if promotion is not None and promotion != chess.QUEEN:
        return 64 + (df + 1) * 3 + _UNDERPROMOS.index(promotion)
    if (df, dr) in _KNIGHT_DELTAS:
        return 56 + _KNIGHT_DELTAS.index((df, dr))
    dist = max(abs(df), abs(dr))
    direction = (df // dist if df else 0, dr // dist if dr else 0)
    return _QUEEN_DIRS.index(direction) * 7 + (dist - 1)


# Lookup table over every geometrically possible (from, to, promo) triple.
_MOVE_TO_INDEX: dict[tuple[int, int, int | None], int] = {}
for _f in range(64):
    for _t in range(64):
        if _f == _t:
            continue
        _df = chess.square_file(_t) - chess.square_file(_f)
        _dr = chess.square_rank(_t) - chess.square_rank(_f)
        is_line = _df == 0 or _dr == 0 or abs(_df) == abs(_dr)
        is_knight = (_df, _dr) in _KNIGHT_DELTAS
        if not (is_line or is_knight):
            continue
        _MOVE_TO_INDEX[(_f, _t, None)] = _f * 73 + _move_plane(_f, _t, None)
        if chess.square_rank(_f) == 6 and _dr == 1 and abs(_df) <= 1:
            for _p in (chess.QUEEN, *_UNDERPROMOS):
                _MOVE_TO_INDEX[(_f, _t, _p)] = _f * 73 + _move_plane(_f, _t, _p)


def _orient(move: chess.Move, turn: bool) -> chess.Move:
    if turn == chess.WHITE:
        return move
    return chess.Move(chess.square_mirror(move.from_square),
                      chess.square_mirror(move.to_square), move.promotion)


def move_to_index(move: chess.Move, turn: bool) -> int:
    """Policy index of ``move`` played by side ``turn``."""
    m = _orient(move, turn)
    return _MOVE_TO_INDEX[(m.from_square, m.to_square, m.promotion)]


def legal_move_indices(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    moves = list(board.legal_moves)
    idx = np.fromiter((move_to_index(m, board.turn) for m in moves), dtype=np.int64,
                      count=len(moves))
    return moves, idx


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode ``board`` as a (NUM_PLANES, 8, 8) float32 array."""
    b = board if board.turn == chess.WHITE else board.mirror()
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    flat = planes.reshape(NUM_PLANES, 64)
    for i, pt in enumerate(_PIECE_ORDER):
        for sq in b.pieces(pt, chess.WHITE):
            flat[i, sq] = 1.0
        for sq in b.pieces(pt, chess.BLACK):
            flat[6 + i, sq] = 1.0
    planes[12] = b.has_kingside_castling_rights(chess.WHITE)
    planes[13] = b.has_queenside_castling_rights(chess.WHITE)
    planes[14] = b.has_kingside_castling_rights(chess.BLACK)
    planes[15] = b.has_queenside_castling_rights(chess.BLACK)
    if b.ep_square is not None and b.has_legal_en_passant():
        flat[16, b.ep_square] = 1.0
    planes[17] = min(board.halfmove_clock, 100) / 100.0
    planes[18] = 1.0 if board.is_repetition(2) else 0.0
    return planes

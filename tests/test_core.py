import chess
import numpy as np
import torch

from neuralchess.data import SampleBuffer
from neuralchess.encoding import NUM_PLANES, POLICY_SIZE, _MOVE_TO_INDEX, encode_board, move_to_index
from neuralchess.mcts import BatchedMCTS, MCTSConfig
from neuralchess.model import ChessNet, NetConfig
from neuralchess.selfplay import SelfPlayConfig, play_match, self_play


def test_move_indices_unique_and_in_range():
    # Queen promotions intentionally share the index of the plain queen-like move.
    vals = [v for (f, t, p), v in _MOVE_TO_INDEX.items() if p != chess.QUEEN]
    assert len(vals) == len(set(vals))
    assert all(0 <= v < POLICY_SIZE for v in vals)


def test_legal_moves_distinct_indices_in_random_games():
    rng = np.random.default_rng(0)
    for _ in range(30):
        b = chess.Board()
        while not b.is_game_over():
            moves = list(b.legal_moves)
            idx = [move_to_index(m, b.turn) for m in moves]
            assert len(set(idx)) == len(idx)
            b.push(moves[rng.integers(len(moves))])


def test_mirror_symmetry():
    # 1.e4 by White and 1...e5 by Black are the same move from the mover's view.
    b = chess.Board()
    i_white = move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)
    b.push_uci("e2e4")
    assert move_to_index(chess.Move.from_uci("e7e5"), chess.BLACK) == i_white
    assert encode_board(chess.Board()).shape == (NUM_PLANES, 8, 8)


def test_underpromotion_indices():
    b = chess.Board("8/P7/8/8/8/8/k6p/7K w - - 0 1")
    ids = {move_to_index(m, b.turn) for m in b.legal_moves}
    assert len(ids) == len(list(b.legal_moves))


def test_model_shapes():
    net = ChessNet(NetConfig(blocks=1, channels=16))
    p, v = net(torch.zeros(3, NUM_PLANES, 8, 8))
    assert p.shape == (3, POLICY_SIZE) and v.shape == (3,)


def test_mcts_finds_mate_in_one():
    net = ChessNet(NetConfig(blocks=1, channels=16))
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # Ra8#
    root = BatchedMCTS(net, MCTSConfig(simulations=400)).search([board])[0]
    best = root.moves[int(np.argmax([c.visits for c in root.children]))]
    assert best.uci() == "a1a8"


def test_selfplay_and_buffer_roundtrip(tmp_path):
    net = ChessNet(NetConfig(blocks=1, channels=16))
    samples, stats = self_play(net, MCTSConfig(simulations=4), SelfPlayConfig(games=2, max_plies=20))
    assert stats["positions"] == len(samples) > 0
    buf = SampleBuffer(1000)
    buf.add_many(samples)
    buf.save(tmp_path / "s.npz")
    buf2 = SampleBuffer.from_dir(str(tmp_path), 1000)
    x, pi, z = buf2.sample(8, np.random.default_rng(0))
    assert x.shape == (8, NUM_PLANES, 8, 8)
    assert torch.allclose(pi.sum(1), torch.ones(8), atol=1e-2)


def test_match_vs_random_runs():
    net = ChessNet(NetConfig(blocks=1, channels=16))
    w, d, l = play_match(net, None, games=2, simulations=2, max_plies=30)
    assert w + d + l == 2

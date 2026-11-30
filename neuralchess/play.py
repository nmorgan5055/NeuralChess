"""Play against the network: interactive terminal game or UCI engine."""
from __future__ import annotations

import sys
import time

import chess
import numpy as np

from .mcts import BatchedMCTS, MCTSConfig, choose_move
from .model import ChessNet, load_checkpoint


class Engine:
    def __init__(self, model_path: str | None, simulations: int = 400, device: str = "cpu"):
        if model_path:
            self.model, _ = load_checkpoint(model_path, device)
        else:
            self.model = ChessNet().to(device)  # untrained - plays nonsense
        self.mcts = BatchedMCTS(self.model, MCTSConfig(simulations=simulations), device)
        self.simulations = simulations
        self.rng = np.random.default_rng()

    def best_move(self, board: chess.Board, simulations: int | None = None,
                  movetime: float | None = None):
        # Cheap tactical safety net: never miss a mate in one, even if the policy prior is tiny.
        for m in board.legal_moves:
            board.push(m)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return m, 1.0, 0
        deadline = time.monotonic() + movetime if movetime else None
        sims = simulations or (10**9 if movetime else self.simulations)
        root = self.mcts.search([board], simulations=sims, deadline=deadline)[0]
        i = choose_move(root, 0.0, self.rng)
        child = root.children[i]
        # Score from the engine's perspective in [-1, 1].
        score = -child.q() if child.visits else 0.0
        return root.moves[i], score, root.visits


def play_terminal(model_path: str | None, simulations: int, human_color: str, device: str = "cpu"):
    engine = Engine(model_path, simulations, device)
    board = chess.Board()
    human = chess.WHITE if human_color.lower().startswith("w") else chess.BLACK
    print("Enter moves in SAN (e4, Nf3, O-O) or UCI (e2e4). Commands: undo, fen, quit\n")
    while not board.is_game_over(claim_draw=True):
        print(board.unicode(invert_color=True, borders=True, orientation=human))
        if board.turn == human:
            text = input("\nyour move> ").strip()
            if text in ("quit", "exit"):
                return
            if text == "undo":
                for _ in range(2 if len(board.move_stack) >= 2 else len(board.move_stack)):
                    board.pop()
                continue
            if text == "fen":
                print(board.fen())
                continue
            try:
                move = board.parse_san(text)
            except ValueError:
                try:
                    move = chess.Move.from_uci(text)
                    if move not in board.legal_moves:
                        raise ValueError
                except ValueError:
                    print("Illegal or unrecognised move.")
                    continue
            board.push(move)
        else:
            t0 = time.time()
            move, score, n = engine.best_move(board)
            print(f"\nengine plays {board.san(move)}  (eval {score:+.2f}, {n} visits, {time.time() - t0:.1f}s)\n")
            board.push(move)
    print(board.unicode(invert_color=True, borders=True, orientation=human))
    print("Game over:", board.result(claim_draw=True))


def uci_loop(model_path: str | None, simulations: int, device: str = "cpu"):
    """Minimal UCI protocol, enough for Arena, Cute Chess, BanksiaGUI, lichess-bot..."""
    engine = Engine(model_path, simulations, device)
    board = chess.Board()
    out = sys.stdout
    for line in sys.stdin:
        tokens = line.split()
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "uci":
            print("id name NeuralChess\nid author NeuralChess\n"
                  f"option name Simulations type spin default {simulations} min 1 max 100000\nuciok", file=out)
        elif cmd == "isready":
            print("readyok", file=out)
        elif cmd == "setoption" and "name" in tokens and "value" in tokens:
            name = tokens[tokens.index("name") + 1].lower()
            if name == "simulations":
                engine.simulations = int(tokens[tokens.index("value") + 1])
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            if "startpos" in tokens:
                board = chess.Board()
            elif "fen" in tokens:
                i = tokens.index("fen")
                end = tokens.index("moves") if "moves" in tokens else len(tokens)
                board = chess.Board(" ".join(tokens[i + 1:end]))
            if "moves" in tokens:
                for m in tokens[tokens.index("moves") + 1:]:
                    board.push_uci(m)
        elif cmd == "go":
            args = dict(zip(tokens[1::2], tokens[2::2]))
            movetime = None
            if "movetime" in args:
                movetime = int(args["movetime"]) / 1000
            elif "wtime" in args or "btime" in args:
                left = int(args.get("wtime" if board.turn == chess.WHITE else "btime", 60000))
                inc = int(args.get("winc" if board.turn == chess.WHITE else "binc", 0))
                movetime = max(0.05, (left / 30 + inc * 0.8) / 1000)
            sims = int(args["nodes"]) if "nodes" in args else (None if movetime else engine.simulations)
            move, score, n = engine.best_move(board, sims, movetime)
            # map [-1, 1] value to an approximate centipawn score for GUIs
            cp = int(round(111.71 * np.tan(1.5620688 * np.clip(score, -0.99, 0.99))))  # Lc0's mapping
            print(f"info depth 1 nodes {n} score cp {cp}", file=out)
            print(f"bestmove {move.uci()}", file=out)
        elif cmd == "quit":
            break
        out.flush()

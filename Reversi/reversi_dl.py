"""
Hybrid Reversi tournament client
Drop-in replacement for greedy_player.py

Design goals:
- Same socket protocol as the provided environment
- White is 1 and goes first, matching reversi_server.py
- No multithreading or multiprocessing in this client
- Under 1,000,000 trainable parameters
- Time-limited to under 5 seconds per move by default
- Hybrid method: alpha-beta / negamax search + optional tiny neural value network
"""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import pickle
import socket
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np

WHITE = 1
BLACK = -1
EMPTY = 0
BOARD_SIZE = 8
HOST = "127.0.0.1"
PORT = 33333
INF = 10**15

DIRECTIONS = (
    (1, 1), (1, 0), (1, -1),
    (0, 1),          (0, -1),
    (-1, 1), (-1, 0), (-1, -1),
)

CORNERS = ((0, 0), (0, 7), (7, 0), (7, 7))
X_SQUARES = ((1, 1), (1, 6), (6, 1), (6, 6))
C_SQUARES = ((0, 1), (1, 0), (0, 6), (1, 7), (6, 0), (7, 1), (6, 7), (7, 6))

CORNER_RISK_MAP = {
    (0, 0): ((0, 1), (1, 0), (1, 1)),
    (0, 7): ((0, 6), (1, 7), (1, 6)),
    (7, 0): ((6, 0), (7, 1), (6, 1)),
    (7, 7): ((6, 7), (7, 6), (6, 6)),
}

POSITION_WEIGHTS = np.array(
    [
        [160, -45, 35, 12, 12, 35, -45, 160],
        [-45, -95, -18, -15, -15, -18, -95, -45],
        [35, -18, 20, 6, 6, 20, -18, 35],
        [12, -15, 6, 4, 4, 6, -15, 12],
        [12, -15, 6, 4, 4, 6, -15, 12],
        [35, -18, 20, 6, 6, 20, -18, 35],
        [-45, -95, -18, -15, -15, -18, -95, -45],
        [160, -45, 35, 12, 12, 35, -45, 160],
    ],
    dtype=np.float32,
)

NEURAL_PLANES = 6
NEURAL_SCALARS = 7
NEURAL_INPUT_DIM = NEURAL_PLANES * 64 + NEURAL_SCALARS


class SearchTimeout(Exception):
    pass


def to_board(board: np.ndarray) -> np.ndarray:
    return np.asarray(board, dtype=np.int8)


def on_board(x: int, y: int) -> bool:
    return 0 <= x < 8 and 0 <= y < 8


def key_board(board: np.ndarray, player: int) -> bytes:
    return board.astype(np.int8, copy=False).tobytes() + bytes([1 if player == WHITE else 2])


def legal_moves_uncached(board: np.ndarray, player: int) -> Tuple[Tuple[int, int], ...]:
    opponent = -player
    moves: List[Tuple[int, int]] = []
    empties = np.argwhere(board == EMPTY)

    for x0, y0 in empties:
        x = int(x0)
        y = int(y0)
        legal = False
        for dx, dy in DIRECTIONS:
            cx = x + dx
            cy = y + dy
            seen_opponent = False
            while on_board(cx, cy) and board[cx, cy] == opponent:
                seen_opponent = True
                cx += dx
                cy += dy
            if seen_opponent and on_board(cx, cy) and board[cx, cy] == player:
                legal = True
                break
        if legal:
            moves.append((x, y))
    return tuple(moves)


def apply_move_uncached(board: np.ndarray, move: Tuple[int, int], player: int) -> np.ndarray:
    x, y = move
    opponent = -player
    child = board.copy()
    child[x, y] = player

    for dx, dy in DIRECTIONS:
        cx = x + dx
        cy = y + dy
        flips: List[Tuple[int, int]] = []
        while on_board(cx, cy) and child[cx, cy] == opponent:
            flips.append((cx, cy))
            cx += dx
            cy += dy
        if flips and on_board(cx, cy) and child[cx, cy] == player:
            for fx, fy in flips:
                child[fx, fy] = player
    return child


def disc_diff(board: np.ndarray, player: int) -> int:
    return int(np.sum(board == player) - np.sum(board == -player))


def corner_diff(board: np.ndarray, player: int) -> int:
    mine = sum(1 for x, y in CORNERS if board[x, y] == player)
    theirs = sum(1 for x, y in CORNERS if board[x, y] == -player)
    return mine - theirs


def risky_square_diff(board: np.ndarray, player: int) -> Tuple[int, int]:
    my_x = opp_x = my_c = opp_c = 0
    for corner, squares in CORNER_RISK_MAP.items():
        if board[corner] != EMPTY:
            continue
        for sq in squares:
            x, y = sq
            if sq in X_SQUARES:
                if board[x, y] == player:
                    my_x += 1
                elif board[x, y] == -player:
                    opp_x += 1
            else:
                if board[x, y] == player:
                    my_c += 1
                elif board[x, y] == -player:
                    opp_c += 1
    return my_x - opp_x, my_c - opp_c


def is_empty_corner_risk_move(board: np.ndarray, move: Tuple[int, int]) -> bool:
    for corner, squares in CORNER_RISK_MAP.items():
        if board[corner] == EMPTY and move in squares:
            return True
    return False


def frontier_count(board: np.ndarray, player: int) -> int:
    total = 0
    for x0, y0 in np.argwhere(board == player):
        x = int(x0)
        y = int(y0)
        for dx, dy in DIRECTIONS:
            cx = x + dx
            cy = y + dy
            if on_board(cx, cy) and board[cx, cy] == EMPTY:
                total += 1
                break
    return total


def potential_mobility(board: np.ndarray, player: int) -> int:
    seen = set()
    for x0, y0 in np.argwhere(board == -player):
        x = int(x0)
        y = int(y0)
        for dx, dy in DIRECTIONS:
            cx = x + dx
            cy = y + dy
            if on_board(cx, cy) and board[cx, cy] == EMPTY:
                seen.add((cx, cy))
    return len(seen)


def stable_edge_score(board: np.ndarray, player: int) -> int:
    stable_mine = set()
    stable_opp = set()

    scans = [
        ((0, 0), (0, 1)), ((0, 0), (1, 0)),
        ((0, 7), (0, -1)), ((0, 7), (1, 0)),
        ((7, 0), (0, 1)), ((7, 0), (-1, 0)),
        ((7, 7), (0, -1)), ((7, 7), (-1, 0)),
    ]

    for (sx, sy), (dx, dy) in scans:
        owner = int(board[sx, sy])
        if owner == EMPTY:
            continue
        x, y = sx, sy
        while on_board(x, y) and board[x, y] == owner:
            if owner == player:
                stable_mine.add((x, y))
            else:
                stable_opp.add((x, y))
            x += dx
            y += dy

    return len(stable_mine) - len(stable_opp)


def terminal_value(board: np.ndarray, player: int) -> float:
    return float(disc_diff(board, player) * 100000.0)


class TinyValueNetwork:
    """
    Small NumPy neural value model.

    Input: 391 handcrafted board features
    Hidden layers: 96 and 48 tanh units
    Output: tanh value in [-1, 1]
    Trainable parameters: 42,337, under the 1,000,000 limit.
    """

    def __init__(self, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.08, (NEURAL_INPUT_DIM, 96)).astype(np.float32)
        self.b1 = np.zeros(96, dtype=np.float32)
        self.W2 = rng.normal(0.0, 0.08, (96, 48)).astype(np.float32)
        self.b2 = np.zeros(48, dtype=np.float32)
        self.W3 = rng.normal(0.0, 0.08, (48, 1)).astype(np.float32)
        self.b3 = np.zeros(1, dtype=np.float32)
        self.loaded = False

    @staticmethod
    def trainable_parameter_count() -> int:
        return NEURAL_INPUT_DIM * 96 + 96 + 96 * 48 + 48 + 48 + 1

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path)
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.W3 = data["W3"].astype(np.float32)
        self.b3 = data["b3"].astype(np.float32)
        self.loaded = True
        return True

    def save(self, path: str) -> None:
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3)

    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        a1 = np.tanh(X @ self.W1 + self.b1)
        a2 = np.tanh(a1 @ self.W2 + self.b2)
        return np.tanh(a2 @ self.W3 + self.b3)

    def predict(self, x: np.ndarray) -> float:
        return float(self.forward_batch(x.reshape(1, -1).astype(np.float32))[0, 0])

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int, lr: float) -> None:
        X = X.astype(np.float32)
        y = y.reshape(-1, 1).astype(np.float32)
        rng = np.random.default_rng(12345)
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0

        for epoch in range(1, epochs + 1):
            order = rng.permutation(X.shape[0])
            losses = []
            for start in range(0, X.shape[0], batch_size):
                idx = order[start:start + batch_size]
                xb = X[idx]
                yb = y[idx]
                n = xb.shape[0]

                z1 = xb @ self.W1 + self.b1
                a1 = np.tanh(z1)
                z2 = a1 @ self.W2 + self.b2
                a2 = np.tanh(z2)
                z3 = a2 @ self.W3 + self.b3
                out = np.tanh(z3)

                loss = float(np.mean((out - yb) ** 2))
                losses.append(loss)

                dz3 = (2.0 / n) * (out - yb) * (1.0 - out * out)
                gW3 = a2.T @ dz3
                gb3 = np.sum(dz3, axis=0)
                dz2 = (dz3 @ self.W3.T) * (1.0 - a2 * a2)
                gW2 = a1.T @ dz2
                gb2 = np.sum(dz2, axis=0)
                dz1 = (dz2 @ self.W2.T) * (1.0 - a1 * a1)
                gW1 = xb.T @ dz1
                gb1 = np.sum(dz1, axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                    m_hat = m[i] / (1.0 - beta1 ** t)
                    v_hat = v[i] / (1.0 - beta2 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)
            print(f"epoch {epoch}/{epochs}, mse={np.mean(losses):.5f}")
        self.loaded = True


class HybridAI:
    def __init__(self, depth: int, endgame: int, time_limit: float, weights: str, neural_weight: float, verbose: bool) -> None:
        self.max_depth = max(1, depth)
        self.endgame = max(1, endgame)
        self.time_limit = min(float(time_limit), 4.85)
        self.verbose = verbose
        self.deadline = 0.0
        self.nodes = 0
        self.tt: Dict[Tuple[bytes, int], Tuple[int, float, int, Optional[Tuple[int, int]]]] = {}
        self.legal_cache: Dict[bytes, Tuple[Tuple[int, int], ...]] = {}
        self.child_cache: Dict[Tuple[bytes, Tuple[int, int]], np.ndarray] = {}
        self.model = TinyValueNetwork()
        loaded = self.model.load(weights)
        self.neural_weight = float(neural_weight) if loaded else 0.0
        if self.verbose:
            print(f"neural model loaded: {loaded}")
            print(f"neural parameters: {self.model.trainable_parameter_count()}")

    def check_time(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout()

    def legal_moves(self, board: np.ndarray, player: int) -> Tuple[Tuple[int, int], ...]:
        k = key_board(board, player)
        moves = self.legal_cache.get(k)
        if moves is None:
            moves = legal_moves_uncached(board, player)
            self.legal_cache[k] = moves
        return moves

    def apply_move(self, board: np.ndarray, move: Tuple[int, int], player: int) -> np.ndarray:
        k = (key_board(board, player), move)
        child = self.child_cache.get(k)
        if child is None:
            child = apply_move_uncached(board, move, player)
            self.child_cache[k] = child
        return child

    def feature_vector(self, board: np.ndarray, player: int) -> np.ndarray:
        own = (board == player).astype(np.float32)
        opp = (board == -player).astype(np.float32)
        empty = (board == EMPTY).astype(np.float32)
        own_moves = np.zeros((8, 8), dtype=np.float32)
        opp_moves = np.zeros((8, 8), dtype=np.float32)
        for x, y in self.legal_moves(board, player):
            own_moves[x, y] = 1.0
        for x, y in self.legal_moves(board, -player):
            opp_moves[x, y] = 1.0
        pos = (POSITION_WEIGHTS / np.max(np.abs(POSITION_WEIGHTS))).astype(np.float32)
        planes = np.stack([own, opp, empty, own_moves, opp_moves, pos], axis=0).reshape(-1)
        xdiff, cdiff = risky_square_diff(board, player)
        my_frontier = frontier_count(board, player)
        opp_frontier = frontier_count(board, -player)
        scalars = np.array(
            [
                disc_diff(board, player) / 64.0,
                (len(self.legal_moves(board, player)) - len(self.legal_moves(board, -player))) / 32.0,
                corner_diff(board, player) / 4.0,
                xdiff / 4.0,
                cdiff / 8.0,
                (opp_frontier - my_frontier) / 64.0,
                np.sum(board == EMPTY) / 64.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([planes, scalars]).astype(np.float32)

    def evaluate(self, board: np.ndarray, player: int) -> float:
        my_moves = self.legal_moves(board, player)
        opp_moves = self.legal_moves(board, -player)

        if not my_moves and not opp_moves:
            return terminal_value(board, player)

        filled = int(np.count_nonzero(board))
        empties = 64 - filled
        my_count = int(np.sum(board == player))
        opp_count = int(np.sum(board == -player))
        my_corner_moves = sum(1 for m in my_moves if m in CORNERS)
        opp_corner_moves = sum(1 for m in opp_moves if m in CORNERS)
        corner_access_score = 100.0 * (my_corner_moves - opp_corner_moves)

        piece_score = 100.0 * (my_count - opp_count) / max(1, my_count + opp_count)
        mobility_score = 100.0 * (len(my_moves) - len(opp_moves)) / max(1, len(my_moves) + len(opp_moves))
        pot_mob_score = 100.0 * (potential_mobility(board, player) - potential_mobility(board, -player)) / max(
            1, potential_mobility(board, player) + potential_mobility(board, -player)
        )
        pos_score = float(np.sum(POSITION_WEIGHTS * (board == player)) - np.sum(POSITION_WEIGHTS * (board == -player)))
        corner_score = 120.0 * corner_diff(board, player)
        xdiff, cdiff = risky_square_diff(board, player)
        danger_score = -120.0 * xdiff - 55.0 * cdiff
        frontier_score = 100.0 * (frontier_count(board, -player) - frontier_count(board, player)) / max(
            1, frontier_count(board, -player) + frontier_count(board, player)
        )
        stable_score = 100.0 * stable_edge_score(board, player)

        if filled < 20:
            piece_weight = -2.2 if player == BLACK else -1.4
            value = (
                6.4 * mobility_score
                + 3.1 * pot_mob_score
                + 1.8 * pos_score
                + 9.5 * corner_score
                + 4.1 * danger_score
                + 3.4 * frontier_score
                + 1.7 * stable_score
                + 12.0 * corner_access_score
                + piece_weight * piece_score
            )
        elif filled < 52:
            piece_weight = 0.25 if player == BLACK and filled < 36 else 0.75
            value = (
                4.9 * mobility_score
                + 1.8 * pot_mob_score
                + 2.0 * pos_score
                + 10.5 * corner_score
                + 3.3 * danger_score
                + 2.5 * frontier_score
                + 3.0 * stable_score
                + 8.5 * corner_access_score
                + piece_weight * piece_score
            )
        else:
            parity = 45.0 if empties % 2 == 1 else -45.0
            value = (
                1.4 * mobility_score
                + 0.6 * pot_mob_score
                + 0.8 * pos_score
                + 10.5 * corner_score
                + 0.8 * danger_score
                + 3.0 * stable_score
                + 3.5 * corner_access_score
                + 10.5 * piece_score
                + parity
            )

        if not my_moves and opp_moves:
            value -= 350.0 if empties > 10 else 30.0
        elif my_moves and not opp_moves:
            value += 350.0 if empties > 10 else 30.0

        if self.neural_weight > 0.0:
            neural_value = self.model.predict(self.feature_vector(board, player)) * 1400.0
            value = (1.0 - self.neural_weight) * value + self.neural_weight * neural_value

        return float(value)

    def move_order_score(self, board: np.ndarray, move: Tuple[int, int], player: int, tt_move: Optional[Tuple[int, int]]) -> float:
        if tt_move == move:
            return 10**9
        x, y = move
        score = float(POSITION_WEIGHTS[x, y])
        if move in CORNERS:
            score += 100000.0
        for corner, squares in CORNER_RISK_MAP.items():
            if board[corner] == EMPTY and move in squares:
                score -= 20000.0 if move in X_SQUARES else 8000.0
            elif board[corner] == player and move in squares:
                score += 2500.0

        child = self.apply_move(board, move, player)
        opp_moves = self.legal_moves(child, -player)
        own_next_moves = self.legal_moves(child, player)
        score -= 145.0 * len(opp_moves)
        score += 45.0 * len(own_next_moves)
        if any(m in CORNERS for m in opp_moves):
            score -= 90000.0
        if any(m in CORNERS for m in own_next_moves):
            score += 18000.0
        score += 24.0 * stable_edge_score(child, player)
        return score

    def ordered_moves(self, board: np.ndarray, player: int, tt_move: Optional[Tuple[int, int]] = None) -> List[Tuple[int, int]]:
        moves = list(self.legal_moves(board, player))
        if not moves:
            return []
        moves.sort(key=lambda m: self.move_order_score(board, m, player, tt_move), reverse=True)
        return moves

    def gives_opponent_corner(self, board: np.ndarray, move: Tuple[int, int], player: int) -> bool:
        child = self.apply_move(board, move, player)
        return any(m in CORNERS for m in self.legal_moves(child, -player))

    def root_ordered_moves(self, board: np.ndarray, player: int, tt_move: Optional[Tuple[int, int]] = None) -> List[Tuple[int, int]]:
        moves = self.ordered_moves(board, player, tt_move)
        if not moves:
            return []
        empties = int(np.sum(board == EMPTY))

        if player == BLACK and empties > 12:
            no_corner_gift = [m for m in moves if not self.gives_opponent_corner(board, m, player)]
            if no_corner_gift:
                moves = no_corner_gift

        if player == BLACK and empties > 18:
            quiet = [m for m in moves if not is_empty_corner_risk_move(board, m)]
            if quiet:
                moves = quiet

        return moves

    def negamax(self, board: np.ndarray, player: int, depth: int, alpha: float, beta: float) -> float:
        self.check_time()
        self.nodes += 1
        original_alpha = alpha
        original_beta = beta
        k = (key_board(board, player), depth)
        entry = self.tt.get(k)
        tt_move = None
        if entry is not None:
            stored_depth, stored_value, flag, stored_move = entry
            tt_move = stored_move
            if stored_depth >= depth:
                if flag == 0:
                    return stored_value
                if flag == 1:
                    alpha = max(alpha, stored_value)
                elif flag == -1:
                    beta = min(beta, stored_value)
                if alpha >= beta:
                    return stored_value

        moves = self.legal_moves(board, player)
        opp_moves = self.legal_moves(board, -player)
        if not moves and not opp_moves:
            return terminal_value(board, player)
        if depth <= 0:
            return self.evaluate(board, player)
        if not moves:
            return -self.negamax(board, -player, depth - 1, -beta, -alpha)

        best_value = -INF
        best_move = None
        for move in self.ordered_moves(board, player, tt_move):
            child = self.apply_move(board, move, player)
            value = -self.negamax(child, -player, depth - 1, -beta, -alpha)
            if value > best_value:
                best_value = value
                best_move = move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break

        if best_value <= original_alpha:
            flag = -1
        elif best_value >= original_beta:
            flag = 1
        else:
            flag = 0
        self.tt[k] = (depth, best_value, flag, best_move)
        return best_value

    def choose_move(self, board: np.ndarray, player: int) -> Tuple[int, int]:
        board = to_board(board)
        self.legal_cache.clear()
        self.child_cache.clear()
        self.nodes = 0
        self.deadline = time.perf_counter() + self.time_limit

        moves = self.legal_moves(board, player)
        if not moves:
            return (-1, -1)

        corners = [m for m in moves if m in CORNERS]
        if corners:
            return corners[0]

        empties = int(np.sum(board == EMPTY))
        if empties <= self.endgame:
            target_depth = empties + 2
        elif empties <= 18:
            target_depth = max(self.max_depth + 1, 9)
        elif len(moves) <= 5:
            target_depth = max(self.max_depth + 1, 8)
        else:
            target_depth = self.max_depth

        if player == BLACK and empties > 16:
            target_depth += 1

        root_moves = self.root_ordered_moves(board, player)
        best_move = root_moves[0]
        best_score = -INF

        try:
            for depth in range(1, target_depth + 1):
                self.check_time()
                current_best = best_move
                current_score = -INF
                alpha = -INF
                beta = INF

                root_order = self.root_ordered_moves(board, player, current_best)
                for move in root_order:
                    self.check_time()
                    child = self.apply_move(board, move, player)
                    score = -self.negamax(child, -player, depth - 1, -beta, -alpha)
                    if score > current_score:
                        current_score = score
                        current_best = move
                    if score > alpha:
                        alpha = score

                best_move = current_best
                best_score = current_score

                if abs(best_score) > 500000:
                    break
        except SearchTimeout:
            pass

        if self.verbose:
            print(f"turn={player}, move={best_move}, score={best_score:.1f}, nodes={self.nodes}")
        return best_move


def choose_training_move(board: np.ndarray, player: int, rng: np.random.Generator, epsilon: float) -> Optional[Tuple[int, int]]:
    moves = list(legal_moves_uncached(board, player))
    if not moves:
        return None
    if rng.random() < epsilon:
        return moves[int(rng.integers(0, len(moves)))]

    def quick_score(move: Tuple[int, int]) -> float:
        child = apply_move_uncached(board, move, player)
        x, y = move
        score = float(POSITION_WEIGHTS[x, y])
        if move in CORNERS:
            score += 5000
        for corner, squares in CORNER_RISK_MAP.items():
            if board[corner] == EMPTY and move in squares:
                score -= 3000 if move in X_SQUARES else 1200
        score -= 80 * len(legal_moves_uncached(child, -player))
        score += 120 * corner_diff(child, player)
        return score

    return max(moves, key=quick_score)


def generate_training_data(games: int, max_positions: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    helper = HybridAI(depth=2, endgame=8, time_limit=0.05, weights="", neural_weight=0.0, verbose=False)
    X_rows: List[np.ndarray] = []
    y_rows: List[float] = []

    for game_idx in range(games):
        board = np.zeros((8, 8), dtype=np.int8)
        board[3, 4] = BLACK
        board[3, 3] = WHITE
        board[4, 3] = BLACK
        board[4, 4] = WHITE
        player = WHITE
        passes = 0
        history: List[Tuple[np.ndarray, int]] = []
        epsilon = max(0.05, 0.28 - 0.22 * (game_idx / max(1, games - 1)))

        while passes < 2 and np.any(board == EMPTY):
            moves = legal_moves_uncached(board, player)
            if not moves:
                passes += 1
                player = -player
                continue
            passes = 0
            if rng.random() < 0.7:
                history.append((board.copy(), player))
            move = choose_training_move(board, player, rng, epsilon)
            if move is not None:
                board = apply_move_uncached(board, move, player)
            player = -player

        white_final = int(np.sum(board == WHITE))
        black_final = int(np.sum(board == BLACK))
        rng.shuffle(history)
        for state, side in history[:10]:
            margin = (white_final - black_final) if side == WHITE else (black_final - white_final)
            helper.legal_cache.clear()
            helper.child_cache.clear()
            teacher = np.tanh(helper.evaluate(state, side) / 4500.0)
            target = 0.65 * np.clip(margin / 32.0, -1.0, 1.0) + 0.35 * teacher
            X_rows.append(helper.feature_vector(state, side))
            y_rows.append(float(np.clip(target, -1.0, 1.0)))
            if len(X_rows) >= max_positions:
                break
        if len(X_rows) >= max_positions:
            break

    return np.stack(X_rows, axis=0).astype(np.float32), np.array(y_rows, dtype=np.float32)


def train_model(args: argparse.Namespace) -> None:
    print("Generating training positions...")
    X, y = generate_training_data(args.games, args.max_positions, args.seed)
    print(f"positions: {X.shape[0]}")
    model = TinyValueNetwork(seed=args.seed)
    params = model.trainable_parameter_count()
    print(f"trainable parameters: {params}")
    if params >= 1_000_000:
        raise RuntimeError("Neural model exceeds the tournament parameter limit.")
    model.train(X, y, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    model.save(args.weights)
    print(f"saved weights to {args.weights}")


def play_client(args: argparse.Namespace) -> None:
    ai = HybridAI(
        depth=args.depth,
        endgame=args.endgame,
        time_limit=args.time_limit,
        weights=args.weights,
        neural_weight=args.neural_weight,
        verbose=args.verbose,
    )

    game_socket = socket.socket()
    game_socket.connect((args.host, args.port))
    try:
        while True:
            data = game_socket.recv(4096)
            if not data:
                break
            turn, board = pickle.loads(data)
            if int(turn) == 0:
                break
            x, y = ai.choose_move(board, int(turn))
            game_socket.send(pickle.dumps([int(x), int(y)]))
    finally:
        game_socket.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid Reversi AI client")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--endgame", type=int, default=16)
    parser.add_argument("--time-limit", type=float, default=4.65)
    parser.add_argument("--weights", default="reversi_tiny_value.npz")
    parser.add_argument("--neural-weight", type=float, default=0.03)
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--train", action="store_true")
    parser.add_argument("--games", type=int, default=1200)
    parser.add_argument("--max-positions", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if TinyValueNetwork.trainable_parameter_count() >= 1_000_000:
        raise RuntimeError("Neural parameter count violates tournament rule.")
    if args.train:
        train_model(args)
    else:
        play_client(args)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as exc:
        code = int(exc.code or 0) if isinstance(exc.code, int) else 0
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(code)
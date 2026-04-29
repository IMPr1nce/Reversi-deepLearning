"""
Pure hybrid Reversi tournament client.

Run with:
python reversi_dl.py

Requirements satisfied:
- Python only
- No multithreading or multiprocessing
- Same socket protocol as the provided greedy_player.py
- White is 1 and goes first
- 0 trainable parameters
- No training code
- No neural network code
- No argparse
- Default move time stays under 5 seconds
"""

import os

# Keep numerical libraries single-threaded if they are imported indirectly.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import pickle
import socket
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np

# Connection settings
HOST = "127.0.0.1"
PORT = 33333

# Tournament settings
SEARCH_DEPTH = 7
ENDGAME_EMPTY_LIMIT = 16
TIME_LIMIT_SECONDS = 4.75
VERBOSE = False

# Board constants
WHITE = 1
BLACK = -1
EMPTY = 0
INF = 10**15

DIRECTIONS = (
    (1, 1), (1, 0), (1, -1),
    (0, 1),          (0, -1),
    (-1, 1), (-1, 0), (-1, -1),
)

CORNERS = ((0, 0), (0, 7), (7, 0), (7, 7))
X_SQUARES = ((1, 1), (1, 6), (6, 1), (6, 6))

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

    for x0, y0 in np.argwhere(board == EMPTY):
        x = int(x0)
        y = int(y0)

        for dx, dy in DIRECTIONS:
            cx = x + dx
            cy = y + dy
            seen_opponent = False

            while on_board(cx, cy) and board[cx, cy] == opponent:
                seen_opponent = True
                cx += dx
                cy += dy

            if seen_opponent and on_board(cx, cy) and board[cx, cy] == player:
                moves.append((x, y))
                break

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
    my_x = 0
    opp_x = 0
    my_c = 0
    opp_c = 0

    for corner, squares in CORNER_RISK_MAP.items():
        if board[corner] != EMPTY:
            continue

        for square in squares:
            x, y = square
            if square in X_SQUARES:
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
        ((0, 0), (0, 1)),
        ((0, 0), (1, 0)),
        ((0, 7), (0, -1)),
        ((0, 7), (1, 0)),
        ((7, 0), (0, 1)),
        ((7, 0), (-1, 0)),
        ((7, 7), (0, -1)),
        ((7, 7), (-1, 0)),
    ]

    for (sx, sy), (dx, dy) in scans:
        owner = int(board[sx, sy])
        if owner == EMPTY:
            continue

        x = sx
        y = sy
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


class HybridAI:
    def __init__(self) -> None:
        self.max_depth = SEARCH_DEPTH
        self.endgame = ENDGAME_EMPTY_LIMIT
        self.time_limit = min(TIME_LIMIT_SECONDS, 4.85)
        self.verbose = VERBOSE
        self.deadline = 0.0
        self.nodes = 0
        self.tt: Dict[Tuple[bytes, int], Tuple[int, float, int, Optional[Tuple[int, int]]]] = {}
        self.legal_cache: Dict[bytes, Tuple[Tuple[int, int], ...]] = {}
        self.child_cache: Dict[Tuple[bytes, Tuple[int, int]], np.ndarray] = {}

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

        my_potential = potential_mobility(board, player)
        opp_potential = potential_mobility(board, -player)
        pot_mob_score = 100.0 * (my_potential - opp_potential) / max(1, my_potential + opp_potential)

        pos_score = float(np.sum(POSITION_WEIGHTS * (board == player)) - np.sum(POSITION_WEIGHTS * (board == -player)))
        corner_score = 120.0 * corner_diff(board, player)

        xdiff, cdiff = risky_square_diff(board, player)
        danger_score = -120.0 * xdiff - 55.0 * cdiff

        my_frontier = frontier_count(board, player)
        opp_frontier = frontier_count(board, -player)
        frontier_score = 100.0 * (opp_frontier - my_frontier) / max(1, opp_frontier + my_frontier)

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

        return float(value)

    def move_order_score(
        self,
        board: np.ndarray,
        move: Tuple[int, int],
        player: int,
        tt_move: Optional[Tuple[int, int]],
    ) -> float:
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

    def ordered_moves(
        self,
        board: np.ndarray,
        player: int,
        tt_move: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[int, int]]:
        moves = list(self.legal_moves(board, player))
        moves.sort(key=lambda m: self.move_order_score(board, m, player, tt_move), reverse=True)
        return moves

    def gives_opponent_corner(self, board: np.ndarray, move: Tuple[int, int], player: int) -> bool:
        child = self.apply_move(board, move, player)
        return any(m in CORNERS for m in self.legal_moves(child, -player))

    def root_ordered_moves(
        self,
        board: np.ndarray,
        player: int,
        tt_move: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[int, int]]:
        moves = self.ordered_moves(board, player, tt_move)
        if not moves:
            return []

        empties = int(np.sum(board == EMPTY))

        if player == BLACK and empties > 12:
            safe = [m for m in moves if not self.gives_opponent_corner(board, m, player)]
            if safe:
                moves = safe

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
        if not root_moves:
            root_moves = self.ordered_moves(board, player)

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
                if not root_order:
                    root_order = self.ordered_moves(board, player, current_best)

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


def play_client() -> None:
    ai = HybridAI()
    game_socket = socket.socket()
    game_socket.connect((HOST, PORT))

    try:
        while True:
            data = game_socket.recv(4096)
            if not data:
                break

            turn, board = pickle.loads(data)
            turn = int(turn)

            if turn == 0:
                break

            x, y = ai.choose_move(board, turn)
            game_socket.send(pickle.dumps([int(x), int(y)]))

    finally:
        game_socket.close()


if __name__ == "__main__":
    try:
        play_client()
    except Exception:
        traceback.print_exc()
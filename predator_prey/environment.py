"""Environment module for the predator-prey simulation.

Provides a simple grid environment with configurable size. The environment
manages agent positions, bounds, and simple move logic.
"""
from typing import Tuple, List
import numpy as np

Position = Tuple[int, int]


class Environment:
    """Grid environment for the simulation.

    Attributes:
        width (int): grid width (x dimension)
        height (int): grid height (y dimension)
        max_steps (int): optional maximum steps per round
    """

    ACTIONS = [
        (0, 0),  # stay
        (0, -1),  # up
        (0, 1),  # down
        (-1, 0),  # left
        (1, 0),  # right
    ]

    def __init__(self, width: int = 20, height: int = 20, seed: int | None = None):
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(seed)
        # obstacles: boolean grid where True indicates a blocked cell
        self.obstacles = np.zeros((self.width, self.height), dtype=bool)
        # hide_spots: boolean grid where True indicates a hide spot (blocks predators only)
        self.hide_spots = np.zeros((self.width, self.height), dtype=bool)
        # traps: integer grid where 0=no trap, >0 indicates slowdown duration
        self.traps = np.zeros((self.width, self.height), dtype=int)

    def in_bounds(self, pos: Position) -> bool:
        """Return True if pos is inside the grid bounds."""
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def clamp(self, pos: Position) -> Position:
        """Clamp a position to remain inside bounds."""
        x, y = pos
        x = max(0, min(self.width - 1, x))
        y = max(0, min(self.height - 1, y))
        return (x, y)

    def random_position(self) -> Position:
        """Return a random valid grid position."""
        # avoid obstacles when sampling
        for _ in range(1000):
            x = int(self.rng.integers(0, self.width))
            y = int(self.rng.integers(0, self.height))
            if not self.is_blocked((x, y)):
                return (x, y)
        # fallback: try to find any free cell deterministically
        for x in range(self.width):
            for y in range(self.height):
                if not self.is_blocked((x, y)):
                    return (x, y)
        # if everything is blocked (degenerate), return (0,0) clamped
        return (0, 0)

    def is_blocked(self, pos: Position) -> bool:
        """Return True if the position is blocked by an obstacle or out of bounds."""
        if not self.in_bounds(pos):
            return True
        x, y = pos
        return bool(self.obstacles[x, y])

    def is_hide_spot(self, pos: Position) -> bool:
        """Return True if the given position is a hide spot."""
        if not self.in_bounds(pos):
            return False
        x, y = pos
        return bool(self.hide_spots[x, y])

    def add_random_obstacles(self, count: int, seed: int | None = None) -> None:
        """Place a number of random obstacles on the grid.

        This will avoid blocking all cells; it will try to place `count`
        obstacles randomly while leaving at least a few free cells.
        """
        rng = np.random.default_rng(seed)
        attempts = 0
        placed = 0
        max_attempts = count * 20 + 100
        while placed < count and attempts < max_attempts:
            x = int(rng.integers(0, self.width))
            y = int(rng.integers(0, self.height))
            if not self.obstacles[x, y]:
                self.obstacles[x, y] = True
                placed += 1
            attempts += 1

    def add_random_traps(self, count: int, slow_steps: int = 2, seed: int | None = None) -> None:
        """Place random traps that slow agents for `slow_steps` when stepped on."""
        rng = np.random.default_rng(seed)
        attempts = 0
        placed = 0
        max_attempts = count * 20 + 100
        while placed < count and attempts < max_attempts:
            x = int(rng.integers(0, self.width))
            y = int(rng.integers(0, self.height))
            if not self.obstacles[x, y] and self.traps[x, y] == 0:
                self.traps[x, y] = slow_steps
                placed += 1
            attempts += 1

    def add_random_hide_spots(self, count: int, seed: int | None = None) -> None:
        """Place random hide spots that only affect predators (predators cannot enter)."""
        rng = np.random.default_rng(seed)
        attempts = 0
        placed = 0
        max_attempts = count * 20 + 100
        while placed < count and attempts < max_attempts:
            x = int(rng.integers(0, self.width))
            y = int(rng.integers(0, self.height))
            # don't place hide spot on an obstacle or trap
            if not self.obstacles[x, y] and self.traps[x, y] == 0 and not self.hide_spots[x, y]:
                self.hide_spots[x, y] = True
                placed += 1
            attempts += 1

    def trap_at(self, pos: Position) -> int:
        """Return trap slow_steps at pos (0 if none)."""
        if not self.in_bounds(pos):
            return 0
        x, y = pos
        return int(self.traps[x, y])

    def apply_action(self, pos: Position, action_index: int, agent: object | None = None) -> Position:
        """Return the new position after applying an action index.

        action_index must be a valid index into ACTIONS. Result is clamped.
        """
        dx, dy = self.ACTIONS[action_index]
        new = (pos[0] + dx, pos[1] + dy)
        new = self.clamp(new)
        # If the destination is blocked by an obstacle, stay in place
        if self.is_blocked(new):
            return pos
        # If destination is a hide spot and the agent is a Predator, block entry
        try:
            is_predator = agent.__class__.__name__ == "Predator"
        except Exception:
            is_predator = False
        if is_predator and self.is_hide_spot(new):
            return pos
        return new

    def manhattan_distance(self, a: Position, b: Position) -> int:
        x1, y1 = a
        x2, y2 = b
        return abs(x1 - x2) + abs(y1 - y2)

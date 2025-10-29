"""Agent classes for predator and prey using OOP principles.

Defines an Agent base class and Predator/Prey subclasses. Each agent can
decide an action (index into Environment.ACTIONS) and step to update its
position.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np
from predator_prey.environment import Environment, Position


@dataclass
class Agent:
    """Base class for an agent in the grid.

    Subclasses should implement choose_action to return an integer index for
    movement (0..len(Environment.ACTIONS)-1).
    """

    pos: Position
    slow_timer: int = 0
    # last action taken (index into ACTIONS). Helps break oscillation.
    last_action: int | None = None
    # recent position history to detect being stuck
    _prev_positions: list = field(default_factory=list, init=False, repr=False)
    # how many identical ticks before we force an escape (will use env.rng)
    _stuck_threshold: int = field(default=4, init=False, repr=False)

    def choose_action(self, env: Environment, other: Optional["Agent"]) -> int:
        """Choose an action index. Default: stay still."""
        return 0

    def step(self, env: Environment, other: Optional["Agent"]) -> int:
        """Execute one time-step: choose action and update position.

        If `slow_timer` > 0 the agent is slowed and will lose one tick (stay).
        Returns the action index taken (0 means stay).
        """
        # record current position in history (used to detect being stuck)
        self._prev_positions.append(self.pos)
        if len(self._prev_positions) > self._stuck_threshold:
            # keep window length = threshold
            self._prev_positions.pop(0)

        if self.slow_timer > 0:
            self.slow_timer -= 1
            # staying counts as action 0
            self.last_action = 0
            return 0

        # if we've been in the same position for several ticks, force an escape move
        if len(self._prev_positions) >= self._stuck_threshold and all(p == self.pos for p in self._prev_positions):
            # try to find any action that moves us to a different, non-blocked cell
            candidates = []
            for i in range(len(env.ACTIONS)):
                newp = env.apply_action(self.pos, i, agent=self)
                if newp != self.pos:
                    candidates.append(i)
            if candidates:
                # pick a random escape action most of the time
                if env.rng.random() < 0.9:
                    action = int(env.rng.choice(candidates))
                else:
                    action = self.choose_action(env, other)
            else:
                # no available escape, fall back to normal decision
                action = self.choose_action(env, other)
        else:
            action = self.choose_action(env, other)
        # pass the agent to env.apply_action so environment can apply agent-specific rules
        new_pos = env.apply_action(self.pos, action, agent=self)
        # check for traps on new position (only affect prey by design)
        trap = env.trap_at(new_pos)
        # only Prey are slowed by traps
        if trap and trap > 0 and self.__class__.__name__ == "Prey":
            self.slow_timer = trap
        self.pos = new_pos
        self.last_action = int(action)
        return action


class Predator(Agent):
    """Predator moves to minimize Manhattan distance to the prey."""

    def choose_action(self, env: Environment, other: Optional["Agent"]) -> int:
        if other is None:
            return 0
        best = []
        best_dist = env.manhattan_distance(self.pos, other.pos)
        # try all actions and collect those minimizing distance
        for i in range(len(env.ACTIONS)):
            candidate = env.apply_action(self.pos, i, agent=self)
            d = env.manhattan_distance(candidate, other.pos)
            if d < best_dist:
                best_dist = d
                best = [i]
            elif d == best_dist:
                # tie: include as candidate
                best.append(i)
        # if multiple equally good moves, pick one at random to avoid cycles
        if not best:
            return 0
        return int(env.rng.integers(0, len(best))) if len(best) > 1 else best[0]


class Prey(Agent):
    """Prey moves to maximize Manhattan distance from the predator."""

    def choose_action(self, env: Environment, other: Optional["Agent"]) -> int:
        if other is None:
            return 0
        best = []
        best_dist = env.manhattan_distance(self.pos, other.pos)
        # try all actions and collect those maximizing distance
        for i in range(len(env.ACTIONS)):
            candidate = env.apply_action(self.pos, i, agent=self)
            d = env.manhattan_distance(candidate, other.pos)
            if d > best_dist:
                best_dist = d
                best = [i]
            elif d == best_dist:
                best.append(i)
        if not best:
            return 0
        # random tie-break to avoid oscillation
        return int(env.rng.integers(0, len(best))) if len(best) > 1 else best[0]


class QLearningAgent(Agent):
    """A simple tabular Q-learning agent that uses relative position as state.

    State representation: (dx, dy) where dx = other.x - self.x and dy = other.y - self.y.
    This compresses the full board into a relative-state view which is enough
    for chase/escape behaviour. Q-table is a numpy array shaped
    (2*width-1, 2*height-1, n_actions).
    """

    def __init__(self, pos: Position, alpha: float = 0.5, gamma: float = 0.9, epsilon: float = 0.2, rng: np.random.Generator | None = None):
        super().__init__(pos=pos)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = None  # will be initialized when env dimensions are known
        # Use provided RNG or create one (non-deterministic by default)
        self.rng = rng if rng is not None else np.random.default_rng()

    def _init_q(self, env: Environment):
        w, h = env.width, env.height
        sx = 2 * w - 1
        sy = 2 * h - 1
        self.q_table = np.zeros((sx, sy, len(env.ACTIONS)), dtype=float)
        self._offset_x = w - 1
        self._offset_y = h - 1

    def _state_index(self, env: Environment, other: Optional[Agent]):
        if self.q_table is None:
            self._init_q(env)
        if other is None:
            dx = 0
            dy = 0
        else:
            dx = other.pos[0] - self.pos[0]
            dy = other.pos[1] - self.pos[1]
        return dx + self._offset_x, dy + self._offset_y

    def choose_action(self, env: Environment, other: Optional[Agent]) -> int:
        if self.q_table is None:
            self._init_q(env)
        sx, sy = self._state_index(env, other)
        n_actions = len(env.ACTIONS)
        # epsilon-greedy exploration
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, n_actions))

        # Greedy selection with tie-breaking and small heuristics to avoid oscillation:
        qvals = self.q_table[sx, sy].astype(float).copy()
        # tiny random noise to break exact ties
        qvals += self.rng.random(n_actions) * 1e-6

        # discourage immediate reversal (opposite action) to reduce back-and-forth
        if getattr(self, "last_action", None) is not None:
            opposite = [0, 2, 1, 4, 3]
            last = int(self.last_action)
            if 0 <= last < n_actions:
                opp = opposite[last]
                qvals[opp] -= 0.05

        # for prey, penalize actions that step into traps so they learn to avoid them
        if self.__class__.__name__ == "Prey":
            for i in range(n_actions):
                cand = env.apply_action(self.pos, i, agent=self)
                if env.trap_at(cand) > 0:
                    qvals[i] -= 0.2

        maxv = np.max(qvals)
        # allow small numerical tolerance when selecting equally-good actions
        best = [i for i, v in enumerate(qvals) if abs(v - maxv) < 1e-8]
        if len(best) > 1:
            return int(self.rng.choice(best))
        return int(best[0])

    def learn(self, env: Environment, other: Optional[Agent], action: int, reward: float, next_other: Optional[Agent]):
        """Update Q-table from transition (s, a, r, s')."""
        sx, sy = self._state_index(env, other)
        nsx, nsy = self._state_index(env, next_other)
        q = self.q_table[sx, sy, action]
        q_next = np.max(self.q_table[nsx, nsy])
        self.q_table[sx, sy, action] = q + self.alpha * (reward + self.gamma * q_next - q)

    def save(self, path: str) -> None:
        """Save Q-table and metadata to a numpy .npz file."""
        if self.q_table is None:
            raise RuntimeError("Q-table not initialized")
        np.savez_compressed(path, q=self.q_table, offset_x=self._offset_x, offset_y=self._offset_y)

    def load(self, path: str) -> None:
        """Load Q-table and metadata from a numpy .npz file."""
        data = np.load(path)
        self.q_table = data["q"]
        self._offset_x = int(data["offset_x"])
        self._offset_y = int(data["offset_y"])


class QPredator(Predator, QLearningAgent):
    """Predator that learns with Q-learning."""

    def __init__(self, pos: Position, **kwargs):
        Predator.__init__(self, pos=pos)
        QLearningAgent.__init__(self, pos=pos, **kwargs)


class QPrey(Prey, QLearningAgent):
    """Prey that learns with Q-learning."""

    def __init__(self, pos: Position, **kwargs):
        Prey.__init__(self, pos=pos)
        QLearningAgent.__init__(self, pos=pos, **kwargs)



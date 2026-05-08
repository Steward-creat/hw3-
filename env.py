"""Gridworld environment for HW3 DQN experiments.

Modes:
- static: player, goal, pit, wall fixed
- player: player random, other objects fixed
- random: all objects random, no overlap
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, List
import random
import numpy as np

Position = Tuple[int, int]


@dataclass
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    info: Dict[str, object]


class GridworldEnv:
    ACTIONS = ["U", "D", "L", "R"]
    ACTION_DELTAS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }

    def __init__(
        self,
        size: int = 4,
        mode: str = "static",
        step_reward: float = -1.0,
        goal_reward: float = 10.0,
        pit_reward: float = -10.0,
        wall_penalty: float = -1.0,
        max_steps: int = 50,
        seed: int | None = None,
    ) -> None:
        assert mode in {"static", "player", "random"}
        self.size = size
        self.mode = mode
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.pit_reward = pit_reward
        self.wall_penalty = wall_penalty
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.player: Position = (0, 3)
        self.goal: Position = (0, 0)
        self.pit: Position = (0, 1)
        self.wall: Position = (1, 1)
        self.steps = 0
        self.reset()

    @property
    def state_dim(self) -> int:
        return self.size * self.size * 4

    @property
    def action_dim(self) -> int:
        return 4

    def _all_positions(self) -> List[Position]:
        return [(r, c) for r in range(self.size) for c in range(self.size)]

    def _sample_free_position(self, occupied: set[Position]) -> Position:
        choices = [p for p in self._all_positions() if p not in occupied]
        return self.rng.choice(choices)

    def reset(self) -> np.ndarray:
        self.steps = 0
        if self.mode == "static":
            self.player, self.goal, self.pit, self.wall = (0, 3), (0, 0), (0, 1), (1, 1)
        elif self.mode == "player":
            self.goal, self.pit, self.wall = (0, 0), (0, 1), (1, 1)
            self.player = self._sample_free_position({self.goal, self.pit, self.wall})
        else:
            occupied: set[Position] = set()
            self.goal = self._sample_free_position(occupied); occupied.add(self.goal)
            self.pit = self._sample_free_position(occupied); occupied.add(self.pit)
            self.wall = self._sample_free_position(occupied); occupied.add(self.wall)
            self.player = self._sample_free_position(occupied)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        # 4 channels: player, goal, pit, wall. Flattened for MLP DQN.
        grid = np.zeros((4, self.size, self.size), dtype=np.float32)
        for idx, pos in enumerate([self.player, self.goal, self.pit, self.wall]):
            grid[idx, pos[0], pos[1]] = 1.0
        return grid.reshape(-1)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        self.steps += 1
        dr, dc = self.ACTION_DELTAS[int(action)]
        nr, nc = self.player[0] + dr, self.player[1] + dc
        reward = self.step_reward
        done = False
        event = "move"

        if nr < 0 or nr >= self.size or nc < 0 or nc >= self.size:
            nr, nc = self.player
            reward += self.wall_penalty
            event = "boundary"
        elif (nr, nc) == self.wall:
            nr, nc = self.player
            reward += self.wall_penalty
            event = "wall"

        self.player = (nr, nc)

        if self.player == self.goal:
            reward = self.goal_reward
            done = True
            event = "goal"
        elif self.player == self.pit:
            reward = self.pit_reward
            done = True
            event = "pit"
        elif self.steps >= self.max_steps:
            done = True
            event = "timeout"

        return self.get_state(), float(reward), done, {"event": event, "steps": self.steps}

    def render_ascii(self) -> str:
        cells = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                p = (r, c)
                if p == self.player:
                    row.append("P")
                elif p == self.goal:
                    row.append("G")
                elif p == self.pit:
                    row.append("X")
                elif p == self.wall:
                    row.append("W")
                else:
                    row.append(".")
            cells.append(" ".join(row))
        return "\n".join(cells)

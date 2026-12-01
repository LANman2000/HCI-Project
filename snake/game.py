"""A single game of Snake, designed as an environment for Q-learning.

Usage:
    game = SnakeGame(grid_size=10, seed=0)
    done = False
    while not done:
        action = random.choice(game.ACTIONS)
        state, reward, done, info = game.step(action)

Actions are RELATIVE to the snake's current heading:
    0 = go straight, 1 = turn right, 2 = turn left
This keeps the action space small and makes learned policies independent
of absolute orientation.

The state is a hashable tuple of 11 small ints, so it can be used directly
as a key in a Q-table (e.g. a dict or defaultdict of numpy arrays).
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

Point = Tuple[int, int]  # (x, y); x grows right, y grows down


class SnakeGame:
    # Directions in clockwise order so right/left turns are index +1 / -1.
    UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
    _DELTAS: Dict[int, Point] = {
        UP: (0, -1),
        RIGHT: (1, 0),
        DOWN: (0, 1),
        LEFT: (-1, 0),
    }

    STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2
    ACTIONS: Tuple[int, ...] = (STRAIGHT, TURN_RIGHT, TURN_LEFT)
    N_ACTIONS = len(ACTIONS)

    def __init__(
        self,
        grid_size: int = 10,
        seed: Optional[int] = None,
        reward_food: float = 10.0,
        reward_death: float = -10.0,
        reward_step: float = 0.0,
        reward_toward_food: float = 0.1,
        reward_away_from_food: float = -0.1,
        max_steps_without_food: Optional[int] = None,
    ):
        """
        Args:
            grid_size: Board is grid_size x grid_size.
            seed: Seed for the game's own RNG (reproducible food placement).
            reward_food: Reward for eating food.
            reward_death: Reward for dying (wall, self, or starvation timeout).
            reward_step: Constant per-step reward (e.g. small negative to
                discourage dawdling).
            reward_toward_food / reward_away_from_food: Optional shaping
                rewards based on change in Manhattan distance to food.
                Set both to 0 for pure sparse rewards.
            max_steps_without_food: Episode ends (as a death) if the snake
                goes this many steps without eating. Prevents infinite
                loops during training. Defaults to 100 * snake length,
                recomputed each step.
        """
        if grid_size < 4:
            raise ValueError("grid_size must be at least 4")
        self.grid_size = grid_size
        self.rng = random.Random(seed)

        self.reward_food = reward_food
        self.reward_death = reward_death
        self.reward_step = reward_step
        self.reward_toward_food = reward_toward_food
        self.reward_away_from_food = reward_away_from_food
        self.max_steps_without_food = max_steps_without_food

        # Populated by reset()
        mid = self.grid_size // 2
        head = (mid, mid)
        # Start length 3, heading right, tail extending to the left.
        self.snake = deque([head, (mid - 1, mid), (mid - 2, mid)])
        self._body_set = set(self.snake)
        self.direction = self.RIGHT
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self._place_food()

    def step(self, action: int) -> Tuple[Tuple[int, ...], float, bool, dict]:
        if self.done:
            raise RuntimeError("Game is over; call reset() before step().")
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected one of {self.ACTIONS}")

        # Update heading from relative action.
        if action == self.TURN_RIGHT:
            self.direction = (self.direction + 1) % 4
        elif action == self.TURN_LEFT:
            self.direction = (self.direction - 1) % 4

        dx, dy = self._DELTAS[self.direction]
        old_head = self.snake[0]
        new_head = (old_head[0] + dx, old_head[1] + dy)

        self.steps += 1
        self.steps_since_food += 1
        reward = self.reward_step
        ate = False
        death_reason = None

        # The tail will move away this tick unless we eat, so moving into the
        # current tail cell is legal when not eating.
        will_eat = new_head == self.food
        tail = self.snake[-1]

        if not self._in_bounds(new_head):
            death_reason = "wall"
        elif new_head in self._body_set and not (new_head == tail and not will_eat):
            death_reason = "self"
        else:
            self.snake.appendleft(new_head)
            self._body_set.add(new_head)

            if will_eat:
                ate = True
                self.score += 1
                self.steps_since_food = 0
                reward += self.reward_food
                if len(self.snake) == self.grid_size ** 2:
                    # Board is full: perfect game.
                    self.done = True
                else:
                    self._place_food()
            else:
                removed = self.snake.pop()
                self._body_set.discard(removed)
                # Distance-based shaping
                if self.reward_toward_food or self.reward_away_from_food:
                    d_old = self._manhattan(old_head, self.food)
                    d_new = self._manhattan(new_head, self.food)
                    reward += (
                        self.reward_toward_food if d_new < d_old
                        else self.reward_away_from_food
                    )

            # Starvation timeout
            limit = self.max_steps_without_food or 100 * len(self.snake)
            if not self.done and self.steps_since_food >= limit:
                death_reason = "timeout"

        if death_reason is not None:
            self.done = True
            reward = self.reward_death

        info = {
            "score": self.score,
            "steps": self.steps,
            "ate_food": ate,
            "death_reason": death_reason,
            "length": len(self.snake),
        }
        return self.get_state(), reward, self.done, info

    # Training state consists of the snake's pieces and the food's position
    def get_state(self) -> Tuple[int, ...]:
        return (tuple(self.snake), self.food)

    def get_grid(self) -> List[List[int]]:
        """Full-board array for function-approximation / CNN use.

        0 = empty, 1 = body, 2 = head, 3 = food.
        """
        grid = [[0] * self.grid_size for _ in range(self.grid_size)]
        for x, y in self.snake:
            grid[y][x] = 1
        hx, hy = self.snake[0]
        grid[hy][hx] = 2
        fx, fy = self.food
        grid[fy][fx] = 3
        return grid

    def _in_bounds(self, p: Point) -> bool:
        return 0 <= p[0] < self.grid_size and 0 <= p[1] < self.grid_size

    def _is_danger(self, head: Point, direction: int) -> bool:
        dx, dy = self._DELTAS[direction]
        p = (head[0] + dx, head[1] + dy)
        if not self._in_bounds(p):
            return True
        # The tail vacates its cell on a non-eating move, so it isn't danger.
        return p in self._body_set and p != self.snake[-1]

    @staticmethod
    def _manhattan(a: Point, b: Point) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _place_food(self) -> None:
        free = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in self._body_set
        ]
        self.food = self.rng.choice(free)

    def render(self) -> str:
        chars = {0: ".", 1: "o", 2: "O", 3: "*"}
        return "\n".join(" ".join(chars[c] for c in row) for row in self.get_grid())

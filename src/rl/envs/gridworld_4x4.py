import random
from typing import override

from src.rl.core import Env, EnvRules, Reward


class GridworldEnv(Env[int, int]):
    """
    The 4x4 gridworld of Sutton and Barto, Example 4.1. Cells are numbered row by row:

        [ T] [ 1] [ 2] [ 3]
        [ 4] [ 5] [ 6] [ 7]
        [ 8] [ 9] [10] [11]
        [12] [13] [14] [ T]

    The two T corners (cells 0 and 15) are terminal. An episode starts in any other cell, equally likely,
    and ends on reaching a terminal cell, with no step limit. A move off the grid stays put.
    Every step pays -1, including the one that reaches a terminal cell, and there is no discounting (gamma = 1).

    The optimal policy walks to the nearer terminal cell, for a return of minus the number of moves to it.
    """

    def __init__(self):
        self.SIZE = 4
        """Number of rows, and of columns."""

        self.n_states = self.SIZE * self.SIZE
        """Number of cells, including the terminal ones."""

        self.TERMINAL_STATES = [0, self.n_states - 1]
        """The top-left and bottom-right corners."""

        self.START_STATES = [s for s in range(self.n_states) if s not in self.TERMINAL_STATES]
        """The cells an episode can start from, each equally likely."""

        self.MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        """The (row, column) change of each action: 0 up, 1 down, 2 left, 3 right."""

        self.n_actions = len(self.MOVES)

        self.P: EnvRules[int, int] = {
            state: {action: [(1.0, *self._transition(state, action))] for action in range(self.n_actions)}
            for state in self.START_STATES
        }
        """The rules of the env, for every non-terminal state. Deterministic, so each list has one outcome."""

        self.position = self.START_STATES[0]
        self.done = True
        """Whether reset() must be called before the next step()."""

    def _transition(self, state: int, action: int) -> tuple[int, Reward, bool]:
        """The next cell, reward, and whether the episode ends, after taking action in state."""
        row, column = divmod(state, self.SIZE)
        d_row, d_column = self.MOVES[action]
        row = min(max(row + d_row, 0), self.SIZE - 1)
        column = min(max(column + d_column, 0), self.SIZE - 1)
        next_state = row * self.SIZE + column
        return next_state, -1, next_state in self.TERMINAL_STATES

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        if not (0 <= action and action < self.n_actions):
            raise ValueError(f"action out of range: {action} not in [0,{self.n_actions})")
        if self.done:
            raise RuntimeError("episode over, call reset()")
        _, self.position, reward, self.done = self.P[self.position][action][0]
        return self.position, reward, self.done

    @override
    def reset(self) -> int:
        self.position = random.choice(self.START_STATES)
        self.done = False
        return self.position

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        pass

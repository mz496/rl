import random
from typing import override

from src.rl.core import Env, EnvRules, Reward

type State = tuple[int, int]
"""(position, steps_taken). Both are needed, as the reward depends on the number of steps."""


class CorridorEnv(Env[int, int]):
    """
    A short corridor: start at position 0 or 1 (equally likely) and walk to the goal at the other end.

        [0] - [1] - [2] - [3] - [4]
        start start             goal

    The episode ends on reaching the goal, or after MAX_STEPS steps.
    Only reaching the goal gives reward, and getting there sooner gives more.

    The optimal policy always goes right, for a return of 7 from position 0 or 8 from position 1.
    """

    def __init__(self):
        self.n_states = 5
        """Number of positions 0-4."""

        self.LEFTMOST = 0
        """The leftmost position."""

        self.START_STATES = [0, 1]
        """The positions an episode can start from, each equally likely."""

        self.GOAL_STATE = self.n_states - 1
        """The rightmost position."""

        self.n_actions = 2
        """0 is left, 1 is right. Going left at position 0 stays put."""

        self.MAX_STEPS = 10
        """The episode is cut off after this many steps."""

        self.P: EnvRules[State, int] = {
            (position, steps_taken): {
                action: [(1.0, *self._transition((position, steps_taken), action))]
                for action in range(self.n_actions)
            }
            for position in range(self.GOAL_STATE)
            for steps_taken in range(self.MAX_STEPS)
        }
        """The rules of the env, for every non-terminal state. Deterministic, so each list has one outcome."""

        self.position = self.START_STATES[0]
        self.steps_taken = 0
        self.done = True
        """Whether reset() must be called before the next step()."""

    def _transition(self, state: State, action: int) -> tuple[State, Reward, bool]:
        """The next state, reward, and whether the episode ends, after taking action in state."""
        position, steps_taken = state
        move = 1 if action == 1 else -1
        position = max(position + move, self.LEFTMOST)
        steps_taken += 1

        at_goal = position == self.GOAL_STATE
        reward = self.MAX_STEPS + 1 - steps_taken if at_goal else 0
        done = at_goal or steps_taken == self.MAX_STEPS
        return (position, steps_taken), reward, done

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        if not (0 <= action and action < self.n_actions):
            raise ValueError(f"action out of range: {action} not in [0,{self.n_actions})")
        if self.done:
            raise RuntimeError("episode over, call reset()")
        _, (self.position, self.steps_taken), reward, self.done = self.P[(self.position, self.steps_taken)][action][0]
        return self.position, reward, self.done

    @override
    def reset(self) -> int:
        self.position = random.choice(self.START_STATES)
        self.steps_taken = 0
        self.done = False
        return self.position

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        pass

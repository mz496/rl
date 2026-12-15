from typing import override

from src.rl.core import Env, EnvRules, Reward


class BanditEnv(Env[int, int]):
    """
    A one-step bandit: one action from the start state, then the episode ends.

    The optimal policy always picks argmax(RETURN).
    """

    def __init__(self):
        self.n_states = 1
        """Number of states: only START_STATE."""

        self.START_STATE = 0
        """The special starting state, and the only observation."""

        self.n_actions = 4
        """Number of actions 0-3."""

        self.done = True
        """Whether reset() must be called before the next step()."""

        self.RETURN = [1, 5, 3, 0]
        """RETURN[a] is the return after taking action a."""

        self.P: EnvRules[int, int] = {
            self.START_STATE: {
                action: [(1.0, self.START_STATE, self.RETURN[action], True)] for action in range(self.n_actions)
            }
        }
        """The rules of the env: from START_STATE, action a ends the episode with reward RETURN[a]."""

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        if not (0 <= action and action < self.n_actions):
            raise ValueError(f"action out of range: {action} not in [0,{self.n_actions})")
        if self.done:
            raise RuntimeError("episode over, call reset()")
        self.done = True
        return self.START_STATE, self.RETURN[action], True

    @override
    def reset(self) -> int:
        self.done = False
        return self.START_STATE

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        pass

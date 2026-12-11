from typing import override

from src.rl.core import Env, Reward


class SequenceEnv(Env[int, int]):
    """
    Build a sequence of SEQUENCE_LENGTH digits, one per step, and get a reward at the end.

    The reward comes from an underlying rule that the policy doesn't know.
    Only the best matching substring counts, and repeats earn nothing extra:
    - contains 1,2,3: 10
    - else contains 1,2: 8
    - else contains 1: 5
    - else: 0

    This is like a very simple language model task with verifiable rewards:
    each action is a choice of token, and how neighboring tokens relate determines the reward.
    """

    def __init__(self):
        self.SEQUENCE_LENGTH = 5

        self.n_actions = 10
        """The digits 0-9."""

        self.START_STATE = self.n_actions
        """The observation before any digit has been chosen."""

        self.n_states = self.n_actions + 1
        """
        Number of observations: the previous digit, or START_STATE.

        The reward depends on the whole sequence, but the observation is only the previous digit,
        which is enough to learn the optimal policy.
        """

        self.sequence: list[int] = []
        """The digits chosen so far."""

        self.done = True
        """Whether reset() must be called before the next step()."""

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        if not (0 <= action and action < self.n_actions):
            raise ValueError(f"action out of range: {action} not in [0,{self.n_actions})")
        if self.done:
            raise RuntimeError("episode over, call reset()")
        observations = [self.START_STATE, *self.sequence]
        self.sequence.append(action)
        self.done = len(self.sequence) == self.SEQUENCE_LENGTH
        reward = self.reward(list(zip(observations, self.sequence))) if self.done else 0
        return action, reward, self.done

    @override
    def reset(self) -> int:
        self.sequence = []
        self.done = False
        return self.START_STATE

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        digits = "".join(str(action) for _, action in trajectory)
        for pattern, reward in [("123", 10), ("12", 8), ("1", 5)]:
            if pattern in digits:
                return reward
        return 0

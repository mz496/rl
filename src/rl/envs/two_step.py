from typing import override
import random

from src.rl.core import Env, Reward


class TwoStepEnv(Env[int, int]):
    """
    A Markov Decision Process (MDP) with two steps:
    
    Each step is one of `nS` states from `(s_1, s_2, ..., s_nS)`, and every state can transition to every other state.

    The "RL observation space" is technically then sequences of "MDP states", for example, (s_3,) after 1 step and (s_3, s_5) after 2 steps.

    This is intentionally constructed like a very simple language model task with verifiable rewards:
    - there are |vocab_size| tokens, and each action is a choice over tokens.
    - the observation depends on all of the past history, not just the current MDP state.
    - only the final step provides return; intermediate steps provide 0 return
      (in practice, we may want to reward intermediate reasoning steps; we omit this here as a simplification).
    """
    
    def __init__(self):
        self.nS = 4
        """Number of MDP states"""

        self.nA = 4
        """Number of actions. Equal to the number of MDP states as an action is just a choice of next state."""

        self.obs: list[int] = []
        """
        The observation; the entire sequence of states seen so far.

        At most 2 long: s1 {0,1,2,3} -> s2 {0,1,2,3}.
        """

        self.RETURN = [
            [10,0,0,0],
            [4,4,4,4],
            [1,1,1,1],
            [1,1,1,1]
        ]
        """
        [i][j] is the return after taking two steps i, j.
        """

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        if not (0 <= action and action < self.nA):
            raise ValueError(f"action out of range: {action} not in [0,{self.nA})")
        if len(self.obs) == 2:
            return self.obs[-1], self.RETURN[self.obs[0]][self.obs[1]], True
        else:
            # Next state is equivalent to the action index.
            self.obs.append(action)
            return self.obs[-1], 0, False

    @override
    def reset(self) -> int:
        self.states = []
        return random.choice(range(self.nS))

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        pass

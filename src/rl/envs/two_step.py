from typing import override

from src.rl.core import Env, Reward


class TwoStepEnv(Env[int, int]):
    """
    A Markov Decision Process (MDP) with two steps:
    
    Each step is one of `n_states` states from `(s_1, s_2, ..., s_n_states)`, and every state can transition to every other state.

    The "RL observation space" is technically then sequences of "MDP states".
    For example, (START_STATE, s_3) after 1 step and (START_STATE, s_3, s_5) after 2 steps.

    This is intentionally constructed like a very simple language model task with verifiable rewards:
    - there are |vocab_size| tokens, and each action is a choice over tokens.
    - the observation depends on all of the past history, not just the current MDP state.
    - only the final step provides return; intermediate steps provide 0 return
      (in practice, we may want to reward intermediate reasoning steps; we omit this here as a simplification).
    """
    
    def __init__(self):
        self.n_states = 5
        """Number of MDP states 0-3, plus one (START_STATE) as a starting state."""

        self.START_STATE = 4
        """The special starting state."""

        self.n_actions = 4
        """Number of actions 0-3. Equal to the number of MDP states as an action is just a choice of next state."""

        self.obs: list[int] = []
        """
        The observation; the entire sequence of states seen so far.

        At most 2 long: s1 {0,1,2,3} -> s2 {0,1,2,3}.
        """

        self.RETURN = [
            [10,0,0,0],
            [3,4,2,1],
            [1.1,1.2,1.3,1.4],
            [1.4,1.3,1.2,1.1]
        ]
        """
        [i][j] is the return after taking two steps i, j.
        """

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        if not (0 <= action and action < self.n_actions):
            raise ValueError(f"action out of range: {action} not in [0,{self.n_actions})")
        elif len(self.obs) == 1:
            # Next state is equivalent to the action index.
            self.obs.append(action)
            return self.obs[-1], 0, False
        elif len(self.obs) == 2:
            # Next state is equivalent to the action index.
            self.obs.append(action)
            # Episode complete; read the table to get the return.
            return self.obs[-1], self.RETURN[self.obs[1]][self.obs[2]], True
        elif len(self.obs) == 3:
            raise RuntimeError("episode over, call reset()")
        else:
            raise RuntimeError("invalid state, obs should always have at least the start state (should never reach this)")

    @override
    def reset(self) -> int:
        self.obs = [self.START_STATE]
        return self.START_STATE

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        pass

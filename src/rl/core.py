
from abc import ABC, abstractmethod

from torch import nn
import torch


type Reward = float

type EnvRules[StateType, ActType] = dict[StateType, dict[ActType, list[tuple[float, StateType, Reward, bool]]]]
"""
The rules of an env, in the same format as Gymnasium's FrozenLake:
model[state][action] is a list of (probability, next_state, reward, terminated).
"""

class Env[ActType, ObsType](ABC):
    def __init__(self):
        pass

    @abstractmethod
    def step(self, action: ActType) -> tuple[ObsType, Reward, bool]:
        """
        Takes this action in the environment.

        Returns:
        - the observation after the action is taken
        - the reward of the action
        - whether the action is terminal. If so, the user must call reset().
        """
        pass

    @abstractmethod
    def reset(self) -> ObsType:
        """Resets the environment to an initial state and returns it."""
        pass

    @abstractmethod
    def reward(self, trajectory: list[tuple[ObsType, ActType]]) -> Reward:
        """The reward for this trajectory."""
        pass

class Policy(nn.Module):
    """
    Selects a next action given a state.
    
    Subclasses nn.Module so that this supports neural nets,
    even though for simpler policies we could use a single Tensor with requires_grad=True
    """

    @abstractmethod
    def forward(self, obs: torch.Tensor) -> torch.distributions.Distribution:
        """Takes a batch of observations and returns a distribution over actions."""
        pass
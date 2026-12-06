from typing import Any, override
import torch
from torch import nn
from gymnasium import spaces

from src.rl.core import Env, Policy, Reward


class VanillaPolicyGradient(nn.Module):
    def forward(self, env: Env[Any, Any], policy: Policy):
        pass



class TwoStepEnv(Env[int, int]):
    REWARDS = [[10,0,0,0], [4,4,4,4], [1,1,1,1], [1,1,1,1]]
    def __init__(self):
        self.nS = 5
        self.nA = 4

    @override
    def step(self, action: int) -> tuple[int, Reward, bool]:
        pass

    @override
    def reset(self):
        pass

    @override
    def reward(self, trajectory: list[tuple[int, int]]) -> Reward:
        pass

class TabularPolicy(Policy):
    # TODO: Implement the solution without a policy gradient.
    def __init__(self, nS: int, nA: int):
        super().__init__()
        # Initialize to zeros as the uniform distribution.
        self.nS = nS
        self.nA = nA
        self.logits = torch.nn.Parameter(torch.zeros((nS, nA)))
    def forward(self, obs: torch.Tensor) -> torch.distributions.categorical.Categorical:
        """
        Takes a batch of observations and returns a distribution over actions, one for each.
        
        Input:
        - obs: [B] of ints

        Output:
        - Categorical distribution of logits, [B]
        """
        if not ((obs >= 0).all() and (obs < self.nS).all()):
            raise ValueError(f"obs has a value not in [0, {self.nS}): {obs}")
        
        return torch.distributions.categorical.Categorical(logits=self.logits[obs])


def get_action(policy: nn.Module, obs: torch.Tensor):
    return policy(obs).sample().item()

def compute_loss(obs: torch.Tensor, act: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # TODO: Implement.
    return torch.tensor([])

LEARNING_RATE = 1e-3

# See also:
# https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical
N_EPOCHS = 100
def train():
    env = TwoStepEnv()
    policy = TabularPolicy(env.nS, env.nA)
    for i in range(N_EPOCHS):
        # Note that in each of these, there is one value per step across all episodes, in one flat list.
        batch_obs = []
        batch_acts = []
        batch_weights = [] # for R(tau) weighting in policy gradient

        # Note that in each of these, there is one value per episode.
        batch_rets = [] # for measuring per-episode returns
        batch_lens = [] # for measuring per-episode lengths

        # Reset episode-specific variables
        ep_obs = env.reset() # first obs comes from starting distribution
        ep_done = False # signal from environment that episode is over
        ep_rews = [] # list for rewards accrued throughout ep

        # Sample a batch of episodes (trajectories) according to the policy
        while True:
            # Save obs
            batch_obs.append(obs.copy())

            # Act in the environment, getting a new observation and reward in the process
            act = get_action(policy, torch.as_tensor(ep_obs, dtype=torch.int32))
            ep_obs, ep_reward, ep_done = env.step(act)

            # Save action, reward
            batch_acts.append(act)
            ep_rews.append(rew)

            if ep_done:
                # Episode tau finished, record info about episode and continue to next episode (if any)
                # ep_ret is R(tau): the sum of the rewards across all steps of tau.
                ep_ret = sum(ep_rews)
                ep_len = len(ep_rews)

                # TODO: Finish.

                # Reset episode-specific variables
                obs = env.reset() # first obs comes from starting distribution
                ep_done = False

                # Batch of episodes finished, end loop
                if len(batch_obs) >= BATCH_SIZE:
                    break




        # Update policy
        optimizer = torch.optim.Adam(policy.parameters(), LEARNING_RATE)
        optimizer.zero_grad()
        loss = compute_loss(
            torch.as_tensor(batch_obs, dtype=torch.int32),
            torch.as_tensor(batch_acts, dtype=torch.int32),
            torch.as_tensor(batch_weights, dtype=torch.float32)
        )
        loss.backward()
        optimizer.step()


def main():
    p = TabularPolicy(nS=5,nA=10)
    cat: torch.distributions.categorical.Categorical = p(torch.tensor([1,2,3]))
    print(cat.sample())

if __name__=="__main__":
    main()

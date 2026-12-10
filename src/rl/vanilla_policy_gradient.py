from typing import Any, override
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector
from torch.utils.tensorboard import SummaryWriter
from gymnasium import spaces

from src.rl.core import Env, Policy, Reward
from src.rl.envs.bandit import BanditEnv
from src.rl.envs.two_step import TwoStepEnv


class VanillaPolicyGradient(nn.Module):
    def forward(self, env: Env[Any, Any], policy: Policy):
        pass



class TabularPolicy(Policy):
    # TODO: Implement the solution without a policy gradient.
    def __init__(self, n_states: int, n_actions: int):
        super().__init__()
        # Initialize to zeros as the uniform distribution.
        self.n_states = n_states
        self.n_actions = n_actions
        self.logits = torch.nn.Parameter(torch.zeros((n_states, n_actions)))
    def forward(self, obs: torch.Tensor) -> torch.distributions.categorical.Categorical:
        """
        Takes a batch of observations and returns a distribution over actions, one for each.
        
        Input:
        - obs: [B] of ints

        Output:
        - Categorical distribution of logits, [B]
        """
        if not ((obs >= 0).all() and (obs < self.n_states).all()):
            raise ValueError(f"obs has a value not in [0, {self.n_states}): {obs}")
        
        # https://docs.pytorch.org/docs/2.15/distributions.html#torch.distributions.categorical.Categorical
        return torch.distributions.categorical.Categorical(logits=self.logits[obs])
    
    @override
    def __repr__(self):
        return f"{self.logits.detach()}"


def get_action(policy: nn.Module, obs: torch.Tensor):
    return policy(obs).sample().item()

def compute_loss(policy: Policy, obs: torch.Tensor, act: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    Computes the loss for the J(theta) surrogate.
    
    Each of obs, act, weights has one value per step across all episodes in flat lists. For example:

    o_1_1, o_2_1, o_3_1, ..., o_|e1|_1, o_1_2, o_2_2, o_3_2, ..., o_|e2|_2, ..., o_|eN|_N

    This lets us do an elementwise product instead of the double-sum (sum_t [logp_t]) * (sum_t [weight_t])

    TODO: Implement pytorchified version, as in RLHFBook.

    """
    logp = policy(obs).log_prob(act)
    return -(logp * weights).mean()

LEARNING_RATE = 1e-2
N_EPOCHS = 100 # How many parameter updates to make
BATCH_SIZE = 10 # How many episodes per epoch
def train():
    #env = TwoStepEnv()
    env = BanditEnv()
    policy = TabularPolicy(env.n_states, env.n_actions)
    optimizer = torch.optim.Adam(policy.parameters(), LEARNING_RATE)
    writer = SummaryWriter()
    for i in range(N_EPOCHS):
        # Note that in each of these, there is one value per step across all episodes, in one flat list.
        batch_obs: list[int] = []
        batch_acts: list[int] = []
        batch_weights: list[float] = [] # for R(tau) weighting in policy gradient

        # Note that in each of these, there is one value per episode.
        batch_rets: list[Reward] = [] # for measuring per-episode returns
        batch_lens: list[int] = [] # for measuring per-episode lengths

        # Reset episode-specific variables
        ep_obs = env.reset() # first obs comes from starting distribution
        ep_done = False # signal from environment that episode is over
        ep_rews: list[Reward] = [] # list for rewards accrued throughout ep

        # Sample a batch of episodes (trajectories) according to the policy
        while True:
            # Save obs
            batch_obs.append(ep_obs)

            # Act in the environment, getting a new observation and reward in the process
            act = get_action(policy, torch.as_tensor(ep_obs, dtype=torch.int32))
            ep_obs, ep_rew, ep_done = env.step(act)

            # Save action, reward
            batch_acts.append(act)
            ep_rews.append(ep_rew)

            if ep_done:
                # Episode tau finished, record info about episode and continue to next episode (if any)
                # ep_ret is R(tau): the sum of the rewards across all steps of tau.
                ep_ret = sum(ep_rews)
                ep_len = len(ep_rews)

                # Weight the rewards.
                batch_weights += [ep_ret] * ep_len

                # Append one reward for every step of this episode.
                batch_rets.append(ep_ret)
                batch_lens.append(ep_len)

                # Reset episode-specific variables
                ep_obs = env.reset()
                ep_done = False
                ep_rews = []

                # Batch of episodes finished, end loop
                if len(batch_rets) >= BATCH_SIZE:
                    break




        # Update policy
        optimizer.zero_grad()
        loss = compute_loss(
            policy,
            torch.as_tensor(batch_obs, dtype=torch.int32),
            torch.as_tensor(batch_acts, dtype=torch.int32),
            torch.as_tensor(batch_weights, dtype=torch.float32)
        )
        loss.backward()

        # Print summary stats for this epoch

        # The softmax probabilities that this batch reports, on the latest policy, averaged across each obs in the batch.
        # batch_obs: [n_steps] (for the number of steps accumulated)
        dist: torch.distributions.Categorical = policy(torch.as_tensor(batch_obs)) # [n_steps, n_actions]
        probs = dist.probs.mean(dim=0).detach() # [n_steps, n_actions] -> [n_actions]
        # Policy entropy: 0 is deterministic, ln(n_actions) is uniformly random.
        entropy = dist.entropy().mean().item()
        # The running mean as we continue to add new values
        mean_ret = sum(batch_rets) / len(batch_rets)

        writer.add_scalar("policy/mean_return", mean_ret, i)
        writer.add_scalar("policy/entropy", entropy, i)
        for a, p in enumerate(probs):
            writer.add_scalar(f"prob/action_{a}", p.item(), i)

        params_before = parameters_to_vector(policy.parameters()).detach().clone()

        optimizer.step()

        params_delta = parameters_to_vector(policy.parameters()).detach() - params_before
        max_abs_delta = params_delta.abs().max().item()
        writer.add_scalar("policy/param_update_max_abs_delta", max_abs_delta, i)

        # We ideally want generally not-too-rapidly rising return, falling entropy.
        print(f"{i:4d} ret={mean_ret:.2f} H={entropy:.3f} " + " ".join(f"{p:.2f}" for p in probs))


def main():
    train()

if __name__=="__main__":
    main()

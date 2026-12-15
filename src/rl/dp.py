from src.rl.core import EnvRules, Reward
from src.rl.envs.corridor import CorridorEnv


def value_iteration[S, A](
    model: EnvRules[S, A], gamma: float = 1.0, tolerance: float = 1e-8
) -> tuple[dict[S, Reward], dict[S, A]]:
    """
    Solves an MDP exactly with dynamic programming, given its rules.

    Applies the Bellman optimality update to every state until the values stop changing:
        V*(s) = max_a sum over outcomes of  prob * (reward + gamma * V*(next_state))
    where V*(next_state) is 0 if the episode terminated.

    Returns V* and an optimal policy, each keyed by state.
    """
    values: dict[S, Reward] = {state: 0.0 for state in model}

    def q_value(state: S, action: A) -> Reward:
        return sum(
            prob * (reward + (0.0 if terminated else gamma * values[next_state]))
            for prob, next_state, reward, terminated in model[state][action]
        )

    while True:
        biggest_change = 0.0
        for state in model:
            best = max(q_value(state, action) for action in model[state])
            biggest_change = max(biggest_change, abs(best - values[state]))
            values[state] = best
        if biggest_change < tolerance:
            break

    # The optimal policy takes the action with the highest Q*. Ties go to the first action.
    policy = {
        state: max(model[state], key=lambda action: q_value(state, action))
        for state in model
    }
    return values, policy


def main():
    env = CorridorEnv()
    values, policy = value_iteration(env.P)
    for position in env.START_STATES:
        print(f"V*(start at {position}): {values[(position, 0)]}")

    # Follow the optimal policy from the start.
    obs, done = env.reset(), False
    while not done:
        action = policy[(obs, env.steps_taken)]
        obs, reward, done = env.step(action)
        print(f"action={action} -> position={obs} reward={reward}")


if __name__ == "__main__":
    main()

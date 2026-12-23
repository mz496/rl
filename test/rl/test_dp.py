from src.rl.dp import value_iteration
from src.rl.envs.gridworld_4x4 import GridworldEnv


def test_solves_gridworld():
    env = GridworldEnv()
    values, policy = value_iteration(env.P)
    for state in env.START_STATES:
        row, column = divmod(state, env.SIZE)
        moves_to_terminal = min(row + column, (env.SIZE - 1 - row) + (env.SIZE - 1 - column))
        assert values[state] == -moves_to_terminal

        next_state, _, done = env.P[state][policy[state]][0][1:]
        assert done or values[next_state] == values[state] + 1

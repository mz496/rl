from src.rl.dp import value_iteration
from src.rl.envs.corridor import CorridorEnv


def test_solves_corridor():
    env = CorridorEnv()
    values, policy = value_iteration(env.P)
    assert values[(0, 0)] == 7
    assert values[(1, 0)] == 8
    assert all(policy[(position, position)] == 1 for position in range(env.GOAL_STATE))

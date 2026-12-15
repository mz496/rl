from src.rl.envs.corridor import CorridorEnv


def test_straight_to_goal():
    env = CorridorEnv()
    start = env.reset()
    assert start in env.START_STATES
    for position in range(start + 1, env.GOAL_STATE):
        assert env.step(1) == (position, 0, False)
    assert env.step(1) == (env.GOAL_STATE, 7 + start, True)


def test_starts_at_both_positions():
    env = CorridorEnv()
    assert {env.reset() for _ in range(100)} == {0, 1}

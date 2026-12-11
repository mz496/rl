from src.rl.envs.corridor import CorridorEnv


def test_straight_to_goal():
    env = CorridorEnv()
    assert env.reset() == 0
    assert env.step(1) == (1, 0, False)
    assert env.step(1) == (2, 0, False)
    assert env.step(1) == (3, 0, False)
    assert env.step(1) == (4, 7, True)

from src.rl.envs.two_step import TwoStepEnv


def test_dummy():
    env = TwoStepEnv()
    assert env.nS == 4

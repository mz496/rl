from src.rl.envs.bandit import BanditEnv


def test_one_step_episode():
    env = BanditEnv()
    assert env.reset() == env.START_STATE
    assert env.step(1) == (env.START_STATE, 5, True)

from src.rl.envs.two_step import TwoStepEnv


def test_dummy():
    env = TwoStepEnv()
    s0 = env.reset()
    print(s0)
    print(env.step(2))
    print(env.step(3))



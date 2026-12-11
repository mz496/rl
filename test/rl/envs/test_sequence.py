import pytest

from src.rl.envs.sequence import SequenceEnv


@pytest.mark.parametrize(
    "digits, expected",
    [
        ([0, 1, 2, 3, 0], 10),
        ([1, 2, 0, 1, 2], 8),
        ([1, 1, 1, 1, 1], 5),
        ([3, 2, 0, 3, 2], 0),
    ],
)
def test_reward_at_end_of_sequence(digits: list[int], expected: int):
    env = SequenceEnv()
    env.reset()
    results = [env.step(digit) for digit in digits]
    assert [reward for _, reward, _ in results] == [0, 0, 0, 0, expected]
    assert [done for _, _, done in results] == [False, False, False, False, True]

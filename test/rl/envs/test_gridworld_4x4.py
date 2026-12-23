import pytest

from src.rl.envs.gridworld_4x4 import GridworldEnv

UP, DOWN, LEFT, RIGHT = range(4)


def test_moves_and_walls():
    env = GridworldEnv()
    assert env.P[5][UP] == [(1.0, 1, -1, False)]
    assert env.P[5][DOWN] == [(1.0, 9, -1, False)]
    assert env.P[5][LEFT] == [(1.0, 4, -1, False)]
    assert env.P[5][RIGHT] == [(1.0, 6, -1, False)]
    assert env.P[3][UP] == env.P[3][RIGHT] == [(1.0, 3, -1, False)]


def test_both_corners_are_terminal():
    env = GridworldEnv()
    assert env.P[1][LEFT] == [(1.0, 0, -1, True)]
    assert env.P[14][RIGHT] == [(1.0, 15, -1, True)]


def test_step_until_done():
    env = GridworldEnv()
    env.reset()
    env.position = 2
    assert env.step(LEFT) == (1, -1, False)
    assert env.step(LEFT) == (0, -1, True)
    with pytest.raises(RuntimeError):
        env.step(LEFT)


def test_starts_in_every_non_terminal_cell():
    env = GridworldEnv()
    assert {env.reset() for _ in range(1000)} == set(range(1, 15))

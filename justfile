vpg:
    uv run python -m src.rl.vanilla_policy_gradient

# quiet, fail-fast test run
test:
    uv run pytest -q -x --no-header --disable-warnings -p no:cacheprovider

# forward args to pytest, e.g. `just pytest -s test/rl/envs -k sequence`
pytest *args:
    uv run pytest {{args}}

# view training curves at http://localhost:6006
tb:
    uv run tensorboard --logdir runs

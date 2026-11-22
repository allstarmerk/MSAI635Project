"""Check the nine quoting actions and the finite-horizon Gymnasium interface."""
from itertools import product

import numpy as np
import pytest

from market_making.env import ACTIONS, MarketMakingEnv
from market_making.simulator import SimulatorParams


def test_actions_set_quotes_and_observations_track_inventory_and_remaining_time():
    params = SimulatorParams(T=9)
    env = MarketMakingEnv(params)
    observation, _ = env.reset(seed=12)
    assert env.observation_space.contains(observation)
    np.testing.assert_array_equal(observation, [0.0, 1.0])
    assert env.action_space.n == len(ACTIONS) == 9
    assert set(ACTIONS) == set(product((1, 2, 3), repeat=2))

    for action, (d_bid, d_ask) in enumerate(ACTIONS):
        mid = env.sim.S
        observation, _, terminated, truncated, info = env.step(action)
        assert (info["bid_price"], info["ask_price"]) == pytest.approx(
            (mid - params.tick_size * d_bid, mid + params.tick_size * d_ask)
        )
        assert env.observation_space.contains(observation)
        completed_steps = action + 1
        np.testing.assert_allclose(
            observation, [env.sim.q / params.q_max, (params.T - completed_steps) / params.T]
        )
        assert terminated == (completed_steps == params.T)
        assert not truncated

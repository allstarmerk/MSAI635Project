"""Exercise bounded fractional quotes and match whole-tick actions to the discrete market."""
from unittest.mock import Mock

from gymnasium import spaces
import numpy as np
import pytest

from market_making.env import ACTIONS, MarketMakingEnv
from market_making.simulator import SimulatorParams


def test_box_corners_and_integer_quotes_reproduce_the_discrete_episode():
    params = SimulatorParams(T=len(ACTIONS))
    continuous = MarketMakingEnv(params, continuous=True)
    discrete = MarketMakingEnv(params)
    assert isinstance(continuous.action_space, spaces.Box)
    assert continuous.action_space.shape == (2,) and continuous.action_space.dtype == np.float32
    np.testing.assert_array_equal(continuous.action_space.low, [1.0, 1.0])
    np.testing.assert_array_equal(continuous.action_space.high, [3.0, 3.0])
    continuous.reset(seed=12)
    discrete.reset(seed=12)
    for i, pair in enumerate(ACTIONS):
        obs, *transition = continuous.step(np.array(pair, dtype=np.float32))
        expected_obs, *expected = discrete.step(i)
        np.testing.assert_array_equal(obs, expected_obs)
        assert transition == expected


@pytest.mark.parametrize("quote", [
    1.5, [1.0], [[1.0, 2.0]], [1.0, 2.0, 3.0], [np.nan, 2.0], [1.5, np.inf],
    [3.00000001, 2.0], [2.0, 0.99], ["1.5", "2.0"], [1.5 + 1j, 2.0],
])
def test_invalid_continuous_action_does_not_advance_the_market(quote):
    env = MarketMakingEnv(continuous=True)
    env.reset(seed=12)
    with pytest.raises(ValueError, match="continuous action"):
        env.step(quote)
    assert env.sim.t == 0


def test_fractional_quotes_preserve_fill_prices_cash_and_liquidation_cost():
    params = SimulatorParams(T=1, k=0.0)
    # Non-binary-exact distances expose accidental float32 price or spread arithmetic.
    quote = np.array([1.37, 2.63], dtype=np.float32)
    bid, ask = map(float, quote)
    env = MarketMakingEnv(params, continuous=True)
    env.reset(seed=1)
    env.sim.rng = Mock()
    env.sim.rng.poisson.side_effect = (2, 5)
    env.sim.rng.binomial.side_effect = lambda n, p: n
    env.sim.rng.normal.return_value = 0.0

    _, reward, done, truncated, info = env.step(quote)
    assert done and not truncated
    assert (info["f_bid"], info["f_ask"], env.sim.q) == (5, 2, 3)
    bid_price = params.S0 - bid * params.tick_size
    ask_price = params.S0 + ask * params.tick_size
    assert info["bid_price"] == bid_price
    assert info["ask_price"] == ask_price
    assert env.sim.X == pytest.approx(2 * ask_price - 5 * bid_price, rel=0, abs=1e-12)

    spread = (5 * bid + 2 * ask) * params.tick_size
    assert info["wealth"] == pytest.approx(spread, rel=0, abs=1e-12)
    assert info["liquidation_cost"] == 3 * params.c
    expected_reward = spread - 3 * params.c - params.zeta * (3 / params.q_max) ** 2
    assert reward == pytest.approx(expected_reward, rel=0, abs=1e-12)

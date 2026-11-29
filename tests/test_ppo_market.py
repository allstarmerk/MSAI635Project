"""Check the vector PPO training transitions against the formal scalar market."""
from unittest.mock import Mock

import numpy as np
import pytest

from market_making.ppo_market import BatchedMarket
from market_making.simulator import MarketSimulator, SimulatorParams


def test_batched_transitions_match_scalar_markets_on_shared_draws():
    params = SimulatorParams(T=2, q_max=2, lambda_buy=1.3, lambda_sell=0.7,
                             sigma_ticks=2, zeta=0.4, c_ticks=3)
    batch = BatchedMarket(params, 2, seed=12)
    markets = [MarketSimulator(params) for _ in range(2)]
    np.testing.assert_array_equal(batch.reset(), [[0, 1], [0, 1]])
    quotes = np.array([[1.25, 2.75], [3, 1]])
    # Step one reaches both caps. On step two both sides have potential
    # executions, but only the side that frees capacity may trade at a cap.
    for t, (n_buy, n_sell, raw_ask, raw_bid, shocks) in enumerate([
        ([1, 4], [5, 2], [0, 3], [4, 0], [0.8, -1.0]),
        ([2, 4], [1, 3], [1, 3], [1, 1], [-0.3, 0.7]),
    ]):
        batch.rng = Mock()
        batch.rng.poisson.side_effect = [np.array(n_buy), np.array(n_sell)]
        batch.rng.binomial.side_effect = [np.array(raw_ask), np.array(raw_bid)]
        batch.rng.normal.return_value = np.array(shocks)
        obs, rewards, done = batch.step(quotes)
        assert done == (t == params.T - 1)
        assert [c.args[0] for c in batch.rng.poisson.call_args_list] == [params.lambda_buy, params.lambda_sell]
        for call, counts, distances in zip(batch.rng.binomial.call_args_list,
                                           [n_buy, n_sell], [quotes[:, 1], quotes[:, 0]]):
            np.testing.assert_array_equal(call.args[0], counts)
            np.testing.assert_allclose(call.args[1], np.exp(-params.k * distances))

        for j, sim in enumerate(markets):
            sim.rng = Mock()
            sim.rng.poisson.side_effect = [n_buy[j], n_sell[j]]
            sim.rng.binomial.side_effect = [raw_ask[j], raw_bid[j]]
            sim.rng.normal.return_value = shocks[j]
            expected, reward, terminated, info = sim.step(*quotes[j])
            assert batch.q[j] == sim.q
            assert batch.S[j] == pytest.approx(sim.S)
            assert batch.X[j] == pytest.approx(sim.X)
            assert batch.wealth[j] == pytest.approx(info["wealth"])
            assert rewards[j] == pytest.approx(reward)
            assert terminated == done
            np.testing.assert_array_equal(obs[j], expected)
    np.testing.assert_array_equal(batch.q, [1, -1])
    with pytest.raises(RuntimeError):
        batch.step(quotes)
    np.testing.assert_array_equal(batch.reset(), [[0, 1], [0, 1]])
    np.testing.assert_array_equal(batch.wealth, [0, 0])
    np.testing.assert_array_equal(batch.S, [params.S0, params.S0])


def test_fractional_quote_fill_and_price_distributions():
    params = SimulatorParams(T=1, q_max=500, lambda_buy=1.7, lambda_sell=0.8)
    n = 40_000
    batch = BatchedMarket(params, n, seed=53)
    bid, ask = 1.375, 2.625
    batch.step(np.broadcast_to([bid, ask], (n, 2)))
    # Starting flat, initial-mid wealth is exactly the spread on accepted fills.
    spread_ticks = (batch.X + batch.q * params.S0) / params.tick_size
    bid_units = (spread_ticks + ask * batch.q) / (bid + ask)
    ask_units = bid_units - batch.q
    for fills, rate, distance in [(bid_units, params.lambda_sell, bid), (ask_units, params.lambda_buy, ask)]:
        mean = rate * np.exp(-params.k * distance)
        assert fills.mean() == pytest.approx(mean, abs=6 * np.sqrt(mean / n))
        assert fills.var() == pytest.approx(mean, abs=6 * np.sqrt((mean + 2 * mean**2) / n))
    shocks = (batch.S - params.S0) / params.sigma
    assert shocks.mean() == pytest.approx(0.0, abs=6 / np.sqrt(n))
    assert shocks.var() == pytest.approx(1.0, abs=6 * np.sqrt(2 / n))


def test_seed_replay_and_invalid_quotes_do_not_advance_episode():
    params = SimulatorParams(T=4)
    a, b = [BatchedMarket(params, 8, seed=13) for _ in range(2)]
    for quotes in [np.ones((8, 1)), np.full((8, 2), np.nan), np.full((8, 2), 3.1)]:
        with pytest.raises(ValueError):
            a.step(quotes)
    terminal_prices = []
    for _ in range(2):
        a.reset()
        b.reset()
        for t in range(params.T):
            quotes = np.tile([2.5, 1.75], (8, 1))
            obs_a, reward_a, done_a = a.step(quotes)
            obs_b, reward_b, done_b = b.step(quotes)
            assert done_a == done_b == (t == params.T - 1)
            np.testing.assert_array_equal(obs_a, obs_b)
            np.testing.assert_array_equal(reward_a, reward_b)
            np.testing.assert_array_equal(a.S, b.S)
        terminal_prices.append(a.S.copy())
    assert not np.array_equal(*terminal_prices)

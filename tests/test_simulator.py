"""Market dynamics, baseline quotes, and accounting from the interim report."""
from unittest.mock import Mock

import numpy as np
import pytest

from market_making.baselines import FixedSpreadBaseline
from market_making.simulator import MarketSimulator, SimulatorParams


def test_fixed_spread_tracks_mid_and_balances_cash_and_inventory():
    sim = MarketSimulator(params=SimulatorParams(), seed=0)
    baseline = FixedSpreadBaseline()
    mid_prices = []
    for _ in range(50):
        S_t, q_t, X_t = sim.S, sim.q, sim.X
        mid_prices.append(S_t)
        d_bid, d_ask = baseline.act(q_t, sim.params.q_max, sim.t, sim.params.T)
        assert (d_bid, d_ask) == (2, 2)
        bid_price = S_t - sim.params.tick_size * d_bid
        ask_price = S_t + sim.params.tick_size * d_ask

        _, _, _, info = sim.step(d_bid, d_ask)
        assert (info["bid_price"], info["ask_price"]) == pytest.approx((bid_price, ask_price))

        f_bid, f_ask = info["f_bid"], info["f_ask"]
        expected_q = q_t + f_bid - f_ask
        expected_X = X_t - f_bid * bid_price + f_ask * ask_price

        assert sim.q == expected_q
        assert sim.X == pytest.approx(expected_X)
        assert abs(sim.q) <= sim.params.q_max
    assert len(set(mid_prices)) > 1


def test_poisson_arrival_rates_match_specified_value():
    lam_buy, lam_sell = 1.3, 0.7
    params = SimulatorParams(lambda_buy=lam_buy, lambda_sell=lam_sell, T=20000)
    sim = MarketSimulator(params=params, seed=1)
    sim.reset()

    n_buys, n_sells = [], []
    for _ in range(params.T):
        _, _, done, info = sim.step(2, 2)
        n_buys.append(info["n_buy"])
        n_sells.append(info["n_sell"])
        if done:
            break

    assert np.mean(n_buys) == pytest.approx(lam_buy, abs=0.05)
    assert np.mean(n_sells) == pytest.approx(lam_sell, abs=0.05)


def test_asymmetric_quotes_match_each_side_to_its_fill_probability():
    for d_bid, d_ask in ((1, 3), (2, 2), (3, 1)):
        # A nonbinding cap isolates execution probabilities from inventory restrictions.
        params = SimulatorParams(lambda_buy=3.0, lambda_sell=5.0, k=0.5, T=20000, q_max=1_000_000)
        sim = MarketSimulator(params=params, seed=42)
        buys, sells, bid_fills, ask_fills = 0, 0, 0, 0
        for _ in range(params.T):
            _, _, _, info = sim.step(d_bid, d_ask)
            buys += info["n_buy"]
            sells += info["n_sell"]
            bid_fills += info["f_bid"]
            ask_fills += info["f_ask"]
        assert bid_fills / sells == pytest.approx(np.exp(-params.k * d_bid), abs=0.01)
        assert ask_fills / buys == pytest.approx(np.exp(-params.k * d_ask), abs=0.01)


@pytest.mark.parametrize(
    ("arrivals", "inventory", "fills"),
    [
        ([0, 4, 1, 1], [2, 1], [(2, 0), (0, 1)]),
        ([4, 0, 1, 1], [-2, -1], [(0, 2), (1, 0)]),
    ],
    ids=["long", "short"],
)
def test_inventory_cap_revaluation_and_terminal_liquidation(arrivals, inventory, fills):
    params = SimulatorParams(T=2, q_max=2, k=0.0, sigma_ticks=2.0, c_ticks=3.0, zeta=0.4)
    sim = MarketSimulator(params, seed=1)
    # Reach the cap on step one; on step two only the risk-reducing side can fill.
    sim.rng = Mock(wraps=sim.rng)
    sim.rng.poisson.side_effect = arrivals
    shocks = (1.0, -0.5)
    sim.rng.normal.side_effect = shocks
    d_bid, d_ask = 1, 3
    initial_wealth = sim.wealth
    rewards, penalties = [], []
    for t, (shock, expected_q, expected_fills) in enumerate(zip(shocks, inventory, fills)):
        mid, wealth = sim.S, sim.wealth
        _, reward, done, info = sim.step(d_bid, d_ask)
        assert (info["f_bid"], info["f_ask"]) == expected_fills
        assert sim.q == expected_q
        assert done == (t + 1 == params.T)
        price_move = params.tick_size * params.sigma_ticks * shock
        assert sim.S == pytest.approx(mid + price_move)
        spread_gain = params.tick_size * (d_bid * info["f_bid"] + d_ask * info["f_ask"])
        wealth_change = spread_gain + expected_q * price_move
        assert info["wealth"] - wealth == pytest.approx(wealth_change)
        cost = params.c * abs(expected_q) if done else 0.0
        penalty = params.zeta * (expected_q / params.q_max) ** 2
        assert info["liquidation_cost"] == pytest.approx(cost)
        assert reward == pytest.approx(wealth_change - penalty - cost)
        rewards.append(reward)
        penalties.append(penalty)

    exit_price = sim.S - np.sign(sim.q) * params.c
    liquidated_pnl = sim.X + sim.q * exit_price - initial_wealth
    assert sum(rewards) == pytest.approx(liquidated_pnl - sum(penalties))


def test_brownian_price_increments_zero_mean_and_expected_variance():
    sigma_ticks = 1.5
    params = SimulatorParams(sigma_ticks=sigma_ticks, T=20000)
    sim = MarketSimulator(params=params, seed=7)
    sim.reset()

    prices = [sim.S]
    for _ in range(params.T):
        _, _, done, _ = sim.step(2, 2)
        prices.append(sim.S)
        if done:
            break

    increments = np.diff(prices)
    expected_sigma = sigma_ticks * params.tick_size

    assert np.mean(increments) == pytest.approx(0.0, abs=3 * expected_sigma / np.sqrt(len(increments)))
    assert np.std(increments) == pytest.approx(expected_sigma, rel=0.05)

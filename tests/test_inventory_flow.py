"""Check state-conditioned execution counts on a short, fully specified market."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from analyze_inventory_flow import BANDS, COUNT_FIELDS, replay_episode, summarize_flow
from market_making.baselines import FixedSpreadBaseline
from market_making.simulator import MarketSimulator, SimulatorParams


def test_replay_groups_accepted_fills_by_inventory_before_the_quote():
    # Incoming market buys and sells. At k=0 every candidate order fills before cap clipping.
    orders = [(0, 30), (0, 7), (40, 4), (8, 0), (5, 35), (2, 2)]
    sim = MarketSimulator(SimulatorParams(T=len(orders), k=0.0))
    sim.rng = Mock()
    sim.rng.poisson.side_effect = [n for pair in orders for n in pair]
    sim.rng.binomial.side_effect = lambda n, p: n
    sim.rng.normal.return_value = 0.0
    counts, metrics = replay_episode(FixedSpreadBaseline(2), sim)
    assert tuple(COUNT_FIELDS) == ("steps", "zero_fill_steps", "buy_units", "sell_units")
    expected = np.zeros_like(counts)
    expected[BANDS.index((0, 0))] = (1, 0, 20, 0)
    expected[BANDS.index((20, 20))] = (2, 1, 0, 40)
    expected[BANDS.index((-20, -20))] = (2, 1, 35, 0)
    # Two bids and two asks execute on the last step. Net zero still involves fills.
    expected[BANDS.index((6, 15))] = (1, 0, 2, 2)
    np.testing.assert_array_equal(counts, expected)
    assert metrics["terminal_inv"] == sim.q == 15
    assert counts[:, 2].sum() - counts[:, 3].sum() == sim.q


def test_flow_rates_weight_visits_and_count_distinct_markets():
    # Each array represents two shared markets, four quote steps each.
    band = BANDS.index((1, 5))
    flat = BANDS.index((0, 0))

    def panel(first_market, second_market):
        counts = np.zeros((2, len(BANDS), len(COUNT_FIELDS)), dtype=np.int64)
        counts[:, band] = [first_market, second_market]
        counts[:, flat, 0] = 4 - counts[:, band, 0]
        enters_positive = counts[:, band, 0] > 0
        counts[:, flat, 2] = enters_positive
        counts[:, flat, 1] = counts[:, flat, 0] - enters_positive
        return counts

    records = {
        "fixed_spread": {None: panel((2, 1, 1, 0), (1, 0, 0, 1))},
        "dqn": {101: panel((2, 1, 1, 0), (0, 0, 0, 0)),
                201: panel((2, 1, 0, 2), (3, 1, 6, 1))},
    }
    summary, per_seed = summarize_flow(records)
    rows = summary.set_index(["strategy", "q_min", "q_max"])
    learned = rows.loc[("dqn", 1, 5)]
    assert (learned["steps"], learned["zero_fill_steps"], learned["markets"], learned["models"]) == (7, 3, 2, 2)
    assert (learned["buy_units"], learned["sell_units"], learned["net_buy_units"]) == (7, 3, 4)
    assert learned["buy_per_100_steps"] == pytest.approx(100.0)
    assert learned["sell_per_100_steps"] == pytest.approx(300.0 / 7)
    assert learned["net_buy_per_100_steps"] == pytest.approx(400.0 / 7)
    fixed = rows.loc[("fixed_spread", 1, 5)]
    assert (fixed["models"], fixed["steps"], fixed["markets"]) == (1, 3, 2)
    fixed_by_seed = per_seed[per_seed["strategy"] == "fixed_spread"]
    assert len(fixed_by_seed) == len(BANDS) and fixed_by_seed["training_market_seed"].isna().all()
    empty = rows.loc[("dqn", 20, 20)]
    assert (empty["steps"], empty["models"], empty["markets"]) == (0, 0, 0)
    assert pd.isna(empty["net_buy_per_100_steps"])

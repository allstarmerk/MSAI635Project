"""Check quote aggregation and training coverage using hand-constructed policies."""
import numpy as np

from analyze_quotes import midpoint_quotes, policy_grid
from market_making.agents import TabularAgent
from market_making.dqn import DQNAgent


def test_midpoint_reports_observed_joint_modes_and_ties():
    q_max, horizon = 10, 4
    seeds = [11, 22, 33, 44]
    pairs = [(1, 2), (1, 3), (2, 1), (3, 1)]
    quotes = np.full((len(seeds), 2 * q_max + 1, horizon, 2), 2)
    quotes[:, q_max, horizon // 2] = pairs
    quotes[:, 2 * q_max, horizon // 2] = [(3, 1)] * 3 + [(1, 3)]
    support = np.ones(quotes.shape[:-1], dtype=bool)
    support[0, q_max, horizon // 2] = False
    table = midpoint_quotes({"q_learning": quotes}, {"q_learning": support}, seeds, q_max, horizon)

    flat = table[table["inventory"] == 0].set_index(["d_bid", "d_ask"])
    # The marginal bid and ask modes are both 1. None of the four policies quotes (1, 1).
    assert set(flat.index) == set(pairs)
    assert flat["is_mode"].all()
    assert (flat["model_count"] == 1).all()
    assert (flat["n_supported_models"] == 3).all()
    long = table[table["inventory"] == 10].set_index(["d_bid", "d_ask"])
    assert long.index[long["is_mode"]].tolist() == [(3, 1)]
    assert long.loc[(3, 1), "model_count"] == 3


def test_policy_grid_distinguishes_binned_visits_from_exact_step_visits():
    q_max, horizon = 2, 8
    row = q_max + 1  # inventory +1
    tabular = TabularAgent("q_learning", q_max, horizon, n_time_bins=2)
    tabular.visits[row, 0, 0] = 3
    tabular.Q[row, 0, 4] = 1.0
    tabular_quotes, tabular_support = policy_grid(tabular)
    assert tabular_support[row].tolist() == [False, True, True, True, False, False, False, False]
    np.testing.assert_array_equal(tabular_quotes[row, 1:4], [(2, 2)] * 3)

    dqn = DQNAgent(q_max, horizon, seed=7)
    dqn.state_visits[row, 1:3] = 1
    # Give action 0 the value time_remaining and action 1 a constant 0.8.
    for weights in dqn.online.values():
        weights.fill(0)
    dqn.online["w1"][1, 0] = 1.0
    dqn.online["w2"][0, 0] = 1.0
    dqn.online["w3"][0, 0] = 1.0
    dqn.online["b3"][1] = 0.8
    dqn_quotes, dqn_support = policy_grid(dqn)
    assert dqn_support[row].tolist() == [False, True, True, False, False, False, False, False]
    np.testing.assert_array_equal(dqn_quotes[row, 1:3], [(1, 1), (1, 2)])

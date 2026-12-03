"""Numerical and replay checks for the NumPy DQN market maker."""
import numpy as np
import pytest

from market_making.dqn import DQNAgent
from market_making.env import ACTIONS
from market_making.evaluation import run_episode
from market_making.simulator import MarketSimulator, SimulatorParams


def test_act_uses_normalized_inventory_remaining_time_and_quote_order():
    agent = DQNAgent(q_max=10, T=10, seed=7)
    weights = agent.online
    for value in weights.values():
        value.fill(0)
    # Route positive inventory, negative inventory and remaining time to different actions.
    weights["w1"][0, 0], weights["w1"][0, 1], weights["w1"][1, 2] = 1, -1, 1
    for i, action in enumerate([8, 6, 5]):
        weights["w2"][i, i] = 1
        weights["w3"][i, action] = 1
    weights["b3"][3] = 0.35
    assert agent.act(8, 10, 3, 10) == ACTIONS[8]
    assert agent.act(-9, 10, 8, 10) == ACTIONS[6]
    assert agent.act(0, 10, 1, 10) == ACTIONS[5]
    assert agent.act(3, 10, 8, 10) == ACTIONS[3]
    weights["b3"].fill(0)
    assert agent.act(0, 10, 10, 10) == ACTIONS[0]


def test_target_maximum_terminal_mask_and_periodic_sync():
    agent = DQNAgent(q_max=4, T=8, seed=7)
    for network in (agent.online, agent.target):
        for value in network.values():
            value.fill(0)
    agent.online["b3"][1] = 20
    agent.target["b3"][:] = np.arange(len(ACTIONS))
    states = np.array([[0.25, 0.5], [0.0, 0.0]])
    rewards = np.array([0.5, -2.0])
    dones = np.array([False, True])
    # The online maximum is at action 1. The frozen network's own maximum is at 8.
    expected = [0.5 + agent.config["gamma"] * 8, -2.0]
    np.testing.assert_allclose(agent.targets(rewards, states, dones), expected)

    frozen = {key: value.copy() for key, value in agent.target.items()}
    actions = np.array([2, 5])
    agent.update_batch(states, actions, rewards, states, dones)
    assert agent.online["b3"][2] > 0
    assert agent.online["b3"][5] < 0
    assert agent.gradient_updates == 1
    for key in frozen:
        np.testing.assert_array_equal(agent.target[key], frozen[key])

    agent.gradient_updates = agent.config["target_sync_updates"] - 1
    agent.update_batch(states, actions, rewards, states, dones)
    for key in agent.target:
        np.testing.assert_array_equal(agent.target[key], agent.online[key])
        assert not np.shares_memory(agent.target[key], agent.online[key])


def test_huber_gradients_match_finite_differences():
    agent = DQNAgent(q_max=4, T=8, seed=5)
    # Keep ReLUs away from their kink with both active and inactive hidden units.
    for key, value in agent.online.items():
        value.fill(0.08)
        if key in ("b1", "b2"):
            value[::2], value[1::2] = 0.3, -1.0
    states = np.array([[0.5, 0.75], [-0.25, 0.25]])
    actions = np.array([2, 7])
    predictions = agent.q_values(states)[np.arange(len(states)), actions]
    targets = predictions + [-2.0, 0.25]
    loss, gradients = agent._loss_and_gradients(states, actions, targets)
    assert loss == pytest.approx((1.5 + 0.5 * 0.25**2) / 2)
    expected_bias = np.zeros(len(ACTIONS))
    expected_bias[actions] = [0.5, -0.125]
    np.testing.assert_allclose(gradients["b3"], expected_bias)

    h = 1e-3
    for key, value in agent.online.items():
        grad = gradients[key]
        index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
        assert abs(grad[index]) > 0
        original = value[index]
        value[index] = original + h
        plus, _ = agent._loss_and_gradients(states, actions, targets)
        value[index] = original - h
        minus, _ = agent._loss_and_gradients(states, actions, targets)
        value[index] = original
        assert grad[index] == pytest.approx((plus - minus) / (2 * h), rel=2e-3, abs=3e-5)


def test_seeded_training_and_reloaded_policy_replay(tmp_path):
    params = SimulatorParams(q_max=5, T=48)

    class QuoteRecorder(MarketSimulator):
        def __init__(self):
            super().__init__(params, seed=11)
            self.quotes = []

        def step(self, d_bid, d_ask):
            self.quotes.append((d_bid, d_ask))
            return super().step(d_bid, d_ask)

    agent, repeat = [DQNAgent(params.q_max, params.T, seed=13) for _ in range(2)]
    before = agent.online["w3"].copy()
    sim, second_sim = QuoteRecorder(), QuoteRecorder()
    returns = agent.train(sim, 4)
    repeated_returns = repeat.train(second_sim, 4)
    assert sim.quotes == second_sim.quotes
    # The first episode uses epsilon=1, before any optimizer steps.
    assert len(set(sim.quotes[:params.T])) > 1
    np.testing.assert_array_equal(returns, repeated_returns)
    assert returns.shape == (4,)
    assert np.isfinite(returns).all()
    assert agent.steps_seen == agent.state_visits.sum() == 4 * params.T
    assert agent.gradient_updates > 0
    assert not np.array_equal(agent.online["w3"], before)
    for key in agent.online:
        np.testing.assert_array_equal(agent.online[key], repeat.online[key])

    path = tmp_path / "dqn.npz"
    agent.save(path)
    loaded = DQNAgent.load(path)
    for key in agent.online:
        np.testing.assert_array_equal(loaded.online[key], agent.online[key])
    np.testing.assert_array_equal(loaded.state_visits, agent.state_visits)
    assert run_episode(loaded, params, seed=50) == run_episode(agent, params, seed=50)

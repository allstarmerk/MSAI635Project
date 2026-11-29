"""Verify PPO likelihoods, clipped gradients, return targets and exact interaction budgets."""
import numpy as np
import pytest

from market_making.env import ACTIONS
from market_making.ppo import PPOAgent, gae
from market_making.simulator import SimulatorParams


def test_gae_masks_terminated_lanes_and_bootstraps_unfinished_rollouts():
    rewards = np.array([[1, 10], [2, 20], [3, 30]])
    values = np.array([[0.5, 4], [1, 5], [2, 6]])
    dones = np.array([[False, False], [True, False], [False, True]])
    advantages, returns = gae(rewards, values, dones, bootstrap=np.array([7, 1000]), gae_lambda=0.5)
    # Lane 0 ends in the middle and starts another episode. Only its last step
    # uses V=7. Lane 1 terminates at the final step and must ignore V=1000.
    expected = np.array([[2, 27.5], [1, 33], [8, 24]])
    np.testing.assert_allclose(advantages, expected)
    np.testing.assert_allclose(returns, expected + values)


def test_categorical_policy_reports_joint_action_probability():
    agent = PPOAgent("ppo_discrete", q_max=20, T=200, seed=7)
    states = np.array([[0, 1], [-0.5, 0.75], [0.4, 0.25]])
    logits = np.arange(len(ACTIONS)) / 4.0
    agent.weights["wa"].fill(0)
    agent.weights["ba"][:] = logits
    known_logp = logits - np.log(np.exp(logits).sum())
    actions = np.array([0, 4, 8])
    np.testing.assert_allclose(agent.policy_logp(states, actions), known_logp[actions])
    quotes, sampled, sampled_logp, _ = agent.sample(states)
    np.testing.assert_array_equal(quotes, np.array(ACTIONS)[sampled])
    np.testing.assert_allclose(sampled_logp, known_logp[sampled])
    assert agent.act(0, 20, 0, 200) == ACTIONS[-1]


def test_gaussian_quote_density_includes_squash_jacobian_and_remains_finite_at_bounds():
    agent = PPOAgent("ppo_continuous", q_max=20, T=200, seed=7)
    states = np.array([[0, 1], [-0.5, 0.75], [0.4, 0.25]])
    mu = np.array([0.4, -0.3])
    sigma = np.array([0.7, 1.4])
    agent.weights["wa"].fill(0)
    agent.weights["ba"][:] = mu
    agent.weights["log_std"][:] = np.log(sigma)
    z = np.array([mu, [-2, 1.5], [38, -38]])
    normal = -0.5 * ((z - mu) / sigma)**2 - np.log(sigma * np.sqrt(2 * np.pi))
    expected = (normal + 2 * np.log(np.cosh(z))).sum(axis=1)
    np.testing.assert_allclose(agent.policy_logp(states, z), expected, rtol=1e-12)
    np.testing.assert_allclose(agent.act(0, 20, 0, 200), 2 + np.tanh(mu))
    quotes, sampled_z, logp, _ = agent.sample(states)
    np.testing.assert_allclose(quotes, 2 + np.tanh(sampled_z))
    np.testing.assert_allclose(logp, agent.policy_logp(states, sampled_z))
    agent.weights["ba"][:] = [40, -40]
    quotes, _, saturated_logp, _ = agent.sample(states)
    np.testing.assert_array_equal(quotes, [[3.0, 1.0]] * len(states))
    assert np.isfinite(saturated_logp).all()


@pytest.mark.parametrize("method", ["ppo_discrete", "ppo_continuous"])
def test_ppo_clip_loss_and_gradients_including_shared_trunk(method):
    agent = PPOAgent(method, q_max=20, T=200, seed=7)
    states = np.array([[0, 1], [-0.5, 0.75], [0.4, 0.25], [0.7, 0.15]])
    _, actions, logp, values = agent.sample(states)
    # Rows 0 and 1 hit the flat parts of the objective. Rows 2 and 3 sit
    # outside the same ratio bounds with the opposite signs and retain gradients.
    ratios = np.array([1.4, 0.6, 1.3, 0.7])
    advantages = np.array([1.0, -1.0, -0.8, 0.8])
    old_logp = logp - np.log(ratios)
    returns = values + [0.5, -0.4, 0.2, 0.1]
    batch = (states, actions, old_logp, advantages, returns)
    loss, grads = agent.loss_and_gradients(*batch)
    expected_actor = -np.mean(np.array([1.2, 0.8, 1.3, 0.7]) * advantages)
    assert loss == pytest.approx(expected_actor + 0.25 * np.mean((values - returns)**2))

    rng = np.random.default_rng(42)
    epsilon = 1e-5
    for key, weight in agent.weights.items():
        direction = rng.normal(size=weight.shape)
        direction /= np.linalg.norm(direction)
        original = weight.copy()
        weight[:] = original + epsilon * direction
        plus, _ = agent.loss_and_gradients(*batch)
        weight[:] = original - epsilon * direction
        minus, _ = agent.loss_and_gradients(*batch)
        weight[:] = original
        analytic = np.sum(grads[key] * direction)
        assert analytic == pytest.approx((plus - minus) / (2 * epsilon), rel=1e-5, abs=1e-8), key


@pytest.mark.parametrize("method", ["ppo_discrete", "ppo_continuous"])
def test_partial_lane_block_rollout_and_minibatch_roundtrip(tmp_path, method):
    params = SimulatorParams(q_max=4, T=7)
    agent = PPOAgent(method, params.q_max, params.T, seed=3)
    agent.config.update(rollout_steps=4, minibatch_size=5, epochs=2)
    returns = agent.train(params, n_episodes=5, market_seed=31, n_envs=2)
    assert returns.shape == (5,) and np.isfinite(returns).all()
    # Lane blocks [2, 2, 1] each collect [4, 3] steps. The first two blocks
    # each have four minibatches per epoch, the last block has two per epoch.
    assert (agent.episodes_seen, agent.steps_seen) == (5, 35)
    assert (agent.rollout_updates, agent.gradient_updates) == (6, 20)
    path = tmp_path / f"{method}.npz"
    agent.save(path)
    loaded = PPOAgent.load(path)
    assert loaded.config == agent.config
    assert (loaded.episodes_seen, loaded.steps_seen, loaded.rollout_updates, loaded.gradient_updates) == (5, 35, 6, 20)
    for key, weight in agent.weights.items():
        np.testing.assert_array_equal(weight, loaded.weights[key])
    for q in range(-params.q_max, params.q_max + 1):
        for t in range(params.T):
            assert loaded.act(q, params.q_max, t, params.T) == agent.act(q, params.q_max, t, params.T)
    with pytest.raises(ValueError, match="inference checkpoint"):
        loaded.train(params, n_episodes=1, market_seed=31)

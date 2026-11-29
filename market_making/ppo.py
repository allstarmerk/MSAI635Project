"""NumPy PPO-Clip with categorical or bounded continuous bid/ask quote distances."""
from __future__ import annotations

import json

import numpy as np

from market_making.env import ACTIONS


METHODS = ("ppo_discrete", "ppo_continuous")
QUOTE_PAIRS = np.asarray(ACTIONS)


def gae(rewards, values, dones, bootstrap, gamma=1.0, gae_lambda=0.95):
    """Time-major generalized advantages; bootstrap is V after the last collected step."""
    advantages = np.empty_like(rewards, dtype=float)
    next_advantage = np.zeros_like(bootstrap, dtype=float)
    next_value = bootstrap
    for t in reversed(range(len(rewards))):
        live = 1.0 - dones[t]
        delta = rewards[t] + gamma * live * next_value - values[t]
        next_advantage = delta + gamma * gae_lambda * live * next_advantage
        advantages[t] = next_advantage
        next_value = values[t]
    return advantages, advantages + values


def _orthogonal(rng, n_in, n_out, gain):
    matrix = rng.normal(size=(max(n_in, n_out), min(n_in, n_out)))
    unit, triangular = np.linalg.qr(matrix)
    unit *= np.sign(np.diag(triangular))
    return gain * (unit.T if n_in < n_out else unit)


class PPOAgent:
    def __init__(self, method: str, q_max: int, T: int, seed: int | None = None, learning_rate: float = 0.0003):
        if method not in METHODS or min(q_max, T) < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("expected a supported PPO method, positive inventory cap, horizon and learning rate")
        self.method, self.q_max, self.T = method, q_max, T
        self.continuous = method == "ppo_continuous"
        self.rng = np.random.default_rng(seed)
        self.config = {
            "hidden_sizes": [32, 32], "activation": "tanh", "shared_actor_critic_trunk": True,
            "policy_distribution": "diagonal Gaussian, 2 + tanh(z)" if self.continuous else "categorical",
            "gamma": 1.0, "gae_lambda": 0.95, "clip_ratio": 0.2, "value_coef": 0.5, "entropy_coef": 0.0,
            "rollout_steps": 50, "epochs": 4, "minibatch_size": 256, "normalize_advantage": True,
            "optimizer": "Adam", "learning_rate": float(learning_rate), "max_grad_norm": 0.5,
            "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
            "initialization": "orthogonal, hidden gain sqrt(2), actor gain 0.01, critic gain 1",
        }
        hidden1, hidden2 = self.config["hidden_sizes"]
        n_actor = 2 if self.continuous else len(ACTIONS)
        self.weights = {}
        for name, n_in, n_out, gain in (("1", 2, hidden1, np.sqrt(2)), ("2", hidden1, hidden2, np.sqrt(2)),
                                        ("a", hidden2, n_actor, 0.01), ("v", hidden2, 1, 1.0)):
            self.weights["w" + name] = _orthogonal(self.rng, n_in, n_out, gain)
            self.weights["b" + name] = np.zeros(n_out)
        if self.continuous:
            self.config.update(initial_log_std=-0.5, log_std_bounds=[-4.0, 1.0])
            self.weights["log_std"] = np.full(2, self.config["initial_log_std"])
        self.first_moment = {k: np.zeros_like(v) for k, v in self.weights.items()}
        self.second_moment = {k: np.zeros_like(v) for k, v in self.weights.items()}
        self.steps_seen = self.episodes_seen = self.rollout_updates = self.gradient_updates = 0
        self._inference_only = False

    def _forward(self, states):
        w = self.weights
        h1 = np.tanh(states @ w["w1"] + w["b1"])
        h2 = np.tanh(h1 @ w["w2"] + w["b2"])
        return h1, h2, h2 @ w["wa"] + w["ba"], (h2 @ w["wv"] + w["bv"])[..., 0]

    @staticmethod
    def _categorical(logits):
        shifted = logits - logits.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    def _logp(self, actor, actions):
        if not self.continuous:
            return self._categorical(actor)[np.arange(len(actions)), actions]
        # actions are the sampled latent z. For the same quote, z and its Jacobian
        # stay fixed during optimization. The stable expression also handles large |z|.
        log_std = self.weights["log_std"]
        standardized = (actions - actor) * np.exp(-log_std)
        normal_logp = -0.5 * (standardized**2 + np.log(2 * np.pi)) - log_std
        absolute = np.abs(actions)
        log_jacobian = 2 * (np.log(2.0) - absolute - np.log1p(np.exp(-2 * absolute)))
        return (normal_logp - log_jacobian).sum(axis=1)

    def policy_logp(self, states, actions):
        """Joint quote log probability; pass sampled indices or pre-squash latents."""
        return self._logp(self._forward(states)[2], actions)

    def sample(self, states):
        """Sample one on-policy quote in each lane, retaining its likelihood and value."""
        _, _, actor, values = self._forward(states)
        if self.continuous:
            actions = actor + np.exp(self.weights["log_std"]) * self.rng.normal(size=actor.shape)
            quotes = 2.0 + np.tanh(actions)
            logp = self._logp(actor, actions)
        else:
            log_probs = self._categorical(actor)
            cdf = np.exp(log_probs).cumsum(axis=1)
            uniforms = self.rng.random((len(states), 1))
            actions = (uniforms >= cdf[:, :-1]).sum(axis=1)
            quotes = QUOTE_PAIRS[actions]
            logp = log_probs[np.arange(len(states)), actions]
        return quotes, actions, logp, values

    def act(self, q: int, q_max: int, t: int, T: int):
        state = np.array([q / q_max, (T - t) / T])
        actor = self._forward(state)[2]
        if self.continuous:
            bid, ask = 2.0 + np.tanh(actor)
            return float(bid), float(ask)
        return ACTIONS[int(actor.argmax())]

    def loss_and_gradients(self, states, actions, old_logp, advantages, returns):
        """Negative clipped surrogate and weighted half-MSE critic loss for one minibatch."""
        h1, h2, actor, values = self._forward(states)
        if self.continuous:
            logp = self._logp(actor, actions)
        else:
            log_probs = self._categorical(actor)
            logp = log_probs[np.arange(len(actions)), actions]
        ratio = np.exp(logp - old_logp)
        clip = self.config["clip_ratio"]
        clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
        loss = -np.minimum(ratio * advantages, clipped * advantages).mean()
        # For positive advantages the upper tail is flat; for negative advantages the lower tail is flat.
        active = ~(((advantages > 0) & (ratio > 1 + clip)) | ((advantages < 0) & (ratio < 1 - clip)))
        dlogp = -np.where(active, ratio * advantages, 0.0) / len(actions)
        grads = {}
        if self.continuous:
            residual = actions - actor
            inv_var = np.exp(-2 * self.weights["log_std"])
            dactor = dlogp[:, None] * residual * inv_var
            grads["log_std"] = (dlogp[:, None] * (residual**2 * inv_var - 1)).sum(axis=0)
        else:
            score = -np.exp(log_probs)
            score[np.arange(len(actions)), actions] += 1.0
            dactor = dlogp[:, None] * score
        value_error = values - returns
        coefficient = self.config["value_coef"]
        loss += 0.5 * coefficient * np.mean(value_error**2)
        dvalue = (coefficient / len(actions)) * value_error[:, None]
        dh2 = (dactor @ self.weights["wa"].T + dvalue @ self.weights["wv"].T) * (1 - h2**2)
        dh1 = (dh2 @ self.weights["w2"].T) * (1 - h1**2)
        grads.update({
            "wa": h2.T @ dactor, "ba": dactor.sum(axis=0), "wv": h2.T @ dvalue, "bv": dvalue.sum(axis=0),
            "w2": h1.T @ dh2, "b2": dh2.sum(axis=0), "w1": states.T @ dh1, "b1": dh1.sum(axis=0),
        })
        return float(loss), grads

    def _adam(self, grads):
        norm = np.sqrt(sum(np.sum(g * g) for g in grads.values()))
        if not np.isfinite(norm):
            raise FloatingPointError("nonfinite PPO gradient")
        scale = min(1.0, self.config["max_grad_norm"] / max(norm, 1e-12))
        self.gradient_updates += 1
        beta1, beta2 = self.config["adam_beta1"], self.config["adam_beta2"]
        correction1, correction2 = 1 - beta1**self.gradient_updates, 1 - beta2**self.gradient_updates
        for name, gradient in grads.items():
            g = gradient * scale
            m, v = self.first_moment[name], self.second_moment[name]
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g**2
            self.weights[name] -= self.config["learning_rate"] * (m / correction1) / (
                np.sqrt(v / correction2) + self.config["adam_epsilon"])
        if self.continuous:
            log_std = self.weights["log_std"]
            np.clip(log_std, *self.config["log_std_bounds"], out=log_std)

    def _update_rollout(self, states, actions, old_logp, advantages, targets):
        states = states.reshape(-1, 2)
        actions = actions.reshape(-1, 2) if self.continuous else actions.ravel()
        advantages, targets, old_logp = advantages.ravel(), targets.ravel(), old_logp.ravel()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch_size = self.config["minibatch_size"]
        for _ in range(self.config["epochs"]):
            order = self.rng.permutation(len(states))
            for start in range(0, len(states), batch_size):
                i = order[start:start + batch_size]
                _, grads = self.loss_and_gradients(states[i], actions[i], old_logp[i], advantages[i], targets[i])
                self._adam(grads)
        self.rollout_updates += 1

    def train(self, params, n_episodes: int, market_seed: int, n_envs: int = 32):
        """Collect fresh rollouts, using exactly n_episodes full market paths."""
        from market_making.ppo_market import BatchedMarket

        if self._inference_only:
            raise ValueError("this inference checkpoint does not contain optimizer or training RNG state")
        if min(n_episodes, n_envs) < 1 or (self.q_max, self.T) != (params.q_max, params.T):
            raise ValueError("expected positive episode and lane counts and a matching simulator")
        returns = np.zeros(n_episodes)
        blocks = range(0, n_episodes, n_envs)
        streams = np.random.SeedSequence(market_seed).spawn(len(blocks))
        for start, stream in zip(blocks, streams, strict=True):
            width = min(n_envs, n_episodes - start)
            sim = BatchedMarket(params, width, seed=int(stream.generate_state(1, dtype=np.uint64)[0]))
            observation = sim.reset()
            done = False
            while not done:
                length = min(self.config["rollout_steps"], self.T - sim.t)
                states = np.empty((length, width, 2))
                actions = (np.empty_like(states) if self.continuous
                           else np.empty((length, width), dtype=np.int64))
                old_logp = np.empty((length, width))
                values, rewards = np.empty_like(old_logp), np.empty_like(old_logp)
                dones = np.zeros((length, width), dtype=bool)
                for t in range(length):
                    states[t] = observation
                    quotes, actions[t], old_logp[t], values[t] = self.sample(observation)
                    observation, rewards[t], done = sim.step(quotes)
                    dones[t] = done
                bootstrap = np.zeros(width) if done else self._forward(observation)[3]
                advantages, targets = gae(rewards, values, dones, bootstrap,
                                          self.config["gamma"], self.config["gae_lambda"])
                self._update_rollout(states, actions, old_logp, advantages, targets)
                self.steps_seen += length * width
                returns[start:start + width] += rewards.sum(axis=0)
            self.episodes_seen += width
        return returns

    def save(self, path):
        np.savez_compressed(path, method=self.method, q_max=self.q_max, T=self.T, config=json.dumps(self.config),
                            steps_seen=self.steps_seen, episodes_seen=self.episodes_seen,
                            rollout_updates=self.rollout_updates, gradient_updates=self.gradient_updates, **self.weights)

    @classmethod
    def load(cls, path):
        """Restore the deterministic quote policy and training counters for evaluation."""
        with np.load(path, allow_pickle=False) as data:
            config = json.loads(str(data["config"]))
            agent = cls(str(data["method"]), int(data["q_max"]), int(data["T"]), learning_rate=config["learning_rate"])
            agent.config = config
            for name in agent.weights:
                agent.weights[name] = data[name]
            for name in ("steps_seen", "episodes_seen", "rollout_updates", "gradient_updates"):
                setattr(agent, name, int(data[name]))
            agent._inference_only = True
        return agent

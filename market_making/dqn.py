"""NumPy DQN for the simulator's normalized inventory/time state and nine quotes."""
from __future__ import annotations

import json

import numpy as np

from market_making.env import ACTIONS
from market_making.simulator import MarketSimulator


class DQNAgent:
    method = "dqn"

    def __init__(self, q_max: int, T: int, seed: int | None = None, learning_rate: float = 0.0005):
        if q_max < 1 or T < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("q_max, T and learning_rate must be positive")
        self.q_max, self.T = q_max, T
        self.rng = np.random.default_rng(seed)
        self.config = {
            "hidden_sizes": [32, 32], "activation": "relu", "gamma": 1.0,
            "initialization": "He normal hidden layers; output normal std=0.01/sqrt(fan_in)",
            "optimizer": "Adam", "learning_rate": float(learning_rate),
            "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8, "huber_delta": 1.0,
            "replay_capacity": 20_000, "replay_sampling": "uniform without replacement",
            "batch_size": 64, "learning_starts": 128, "train_every": 16, "target_sync_updates": 250,
            "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.5,
        }
        hidden1, hidden2 = self.config["hidden_sizes"]
        sizes = (2, hidden1, hidden2, len(ACTIONS))
        self.online = {}
        for layer, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
            scale = np.sqrt(2.0 / n_in) if layer < 3 else 0.01 / np.sqrt(n_in)
            self.online[f"w{layer}"] = self.rng.normal(0.0, scale, size=(n_in, n_out))
            self.online[f"b{layer}"] = np.zeros(n_out)
        self.target = {key: value.copy() for key, value in self.online.items()}
        self.first_moment = {key: np.zeros_like(value) for key, value in self.online.items()}
        self.second_moment = {key: np.zeros_like(value) for key, value in self.online.items()}
        self.gradient_updates = 0
        self.steps_seen = 0
        self.state_visits = np.zeros((2 * q_max + 1, T), dtype=np.int64)
        self._inference_only = False

    @staticmethod
    def _forward(states, weights):
        h1 = np.maximum(0.0, states @ weights["w1"] + weights["b1"])
        h2 = np.maximum(0.0, h1 @ weights["w2"] + weights["b2"])
        return h1, h2, h2 @ weights["w3"] + weights["b3"]

    def q_values(self, states: np.ndarray) -> np.ndarray:
        """Evaluate all actions for one normalized observation or a batch."""
        return self._forward(states, self.online)[2]

    def act(self, q: int, q_max: int, t: int, T: int) -> tuple[int, int]:
        observation = np.array([q / q_max, (T - t) / T])
        return ACTIONS[int(self.q_values(observation).argmax())]

    def targets(self, rewards, next_states, dones):
        next_values = self._forward(next_states, self.target)[2].max(axis=1)
        return np.where(dones, rewards, rewards + self.config["gamma"] * next_values)

    def _loss_and_gradients(self, states, actions, targets):
        h1, h2, values = self._forward(states, self.online)
        rows = np.arange(len(actions))
        residual = values[rows, actions] - targets
        threshold = self.config["huber_delta"]
        abs_error = np.abs(residual)
        quadratic = np.minimum(abs_error, threshold)
        loss = np.mean(0.5 * quadratic**2 + threshold * (abs_error - quadratic))

        # Each replay transition contributes a derivative only for its executed quote.
        dvalues = np.zeros_like(values)
        dvalues[rows, actions] = np.clip(residual, -threshold, threshold) / len(actions)
        dh2 = (dvalues @ self.online["w3"].T) * (h2 > 0)
        dh1 = (dh2 @ self.online["w2"].T) * (h1 > 0)
        return loss, {
            "w3": h2.T @ dvalues, "b3": dvalues.sum(axis=0),
            "w2": h1.T @ dh2, "b2": dh2.sum(axis=0),
            "w1": states.T @ dh1, "b1": dh1.sum(axis=0),
        }

    def update_batch(self, states, actions, rewards, next_states, dones) -> float:
        """Fit the online network to a minibatch of fixed one-step DQN targets."""
        targets = self.targets(rewards, next_states, dones)
        loss, grads = self._loss_and_gradients(states, actions, targets)
        self.gradient_updates += 1
        beta1, beta2 = self.config["adam_beta1"], self.config["adam_beta2"]
        correction1 = 1.0 - beta1**self.gradient_updates
        correction2 = 1.0 - beta2**self.gradient_updates
        for key, grad in grads.items():
            m, v = self.first_moment[key], self.second_moment[key]
            m *= beta1
            m += (1.0 - beta1) * grad
            v *= beta2
            v += (1.0 - beta2) * grad**2
            denominator = np.sqrt(v / correction2) + self.config["adam_epsilon"]
            self.online[key] -= self.config["learning_rate"] * (m / correction1) / denominator
        if self.gradient_updates % self.config["target_sync_updates"] == 0:
            for key in self.online:
                np.copyto(self.target[key], self.online[key])
        return float(loss)

    def train(self, sim: MarketSimulator, n_episodes: int) -> np.ndarray:
        """Collect transitions and return the cumulative penalized reward per episode."""
        if self._inference_only:
            raise ValueError("training requires a new DQNAgent; the checkpoint stores an inference policy")
        if n_episodes < 1 or (self.q_max, self.T) != (sim.params.q_max, sim.params.T):
            raise ValueError("training requires a positive episode count and matching inventory limit and horizon")
        capacity, batch_size = self.config["replay_capacity"], self.config["batch_size"]
        states = np.empty((capacity, 2))
        next_states = np.empty_like(states)
        actions = np.empty(capacity, dtype=np.int64)
        rewards = np.empty(capacity)
        dones = np.empty(capacity, dtype=bool)
        count = 0
        returns = np.zeros(n_episodes)
        decay = max(1, int(self.config["eps_decay_frac"] * n_episodes))
        for episode in range(n_episodes):
            epsilon = self.config["eps_start"] + min(1.0, episode / decay) * (
                self.config["eps_end"] - self.config["eps_start"]
            )
            observation = sim.reset()
            done = False
            while not done:
                self.state_visits[sim.q + self.q_max, sim.t] += 1
                if self.rng.random() < epsilon:
                    action = int(self.rng.integers(len(ACTIONS)))
                else:
                    action = int(self.q_values(observation).argmax())
                following, reward, done, _ = sim.step(*ACTIONS[action])
                slot = count % capacity
                states[slot], next_states[slot] = observation, following
                actions[slot], rewards[slot], dones[slot] = action, reward, done
                count += 1
                self.steps_seen += 1
                if count >= self.config["learning_starts"] and self.steps_seen % self.config["train_every"] == 0:
                    batch = self.rng.choice(min(count, capacity), size=batch_size, replace=False)
                    self.update_batch(states[batch], actions[batch], rewards[batch], next_states[batch], dones[batch])
                returns[episode] += reward
                observation = following
        return returns

    def save(self, path) -> None:
        """Save an inference checkpoint, including coverage for policy visualization."""
        np.savez_compressed(path, method=self.method, q_max=self.q_max, T=self.T,
                            config=json.dumps(self.config), steps_seen=self.steps_seen,
                            gradient_updates=self.gradient_updates, state_visits=self.state_visits, **self.online)

    @classmethod
    def load(cls, path) -> "DQNAgent":
        with np.load(path, allow_pickle=False) as data:
            if str(data["method"]) != cls.method:
                raise ValueError("expected a DQN checkpoint")
            config = json.loads(str(data["config"]))
            agent = cls(int(data["q_max"]), int(data["T"]), learning_rate=config["learning_rate"])
            agent.config = config
            for name in agent.online:
                agent.online[name] = data[name]
                agent.target[name] = agent.online[name].copy()
            agent.state_visits = data["state_visits"]
            agent.steps_seen = int(data["steps_seen"])
            agent.gradient_updates = int(data["gradient_updates"])
            agent._inference_only = True
        return agent

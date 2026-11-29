"""Synchronous NumPy training episodes for discrete and continuous PPO quotes."""
from __future__ import annotations

import numpy as np

from market_making.env import QUOTE_DISTANCES
from market_making.simulator import SimulatorParams


class BatchedMarket:
    """Vectorize the scalar simulator's transition law over independent markets.

    Each row starts flat and reaches the horizon together with the other rows.
    Random draws are made in batches. The experiment uses the scalar simulator
    when replaying a particular held-out market seed.
    """

    def __init__(self, params: SimulatorParams, n_envs: int,
                 seed: int | np.random.SeedSequence | None = None):
        if n_envs < 1 or params.T < 1 or params.q_max < 1:
            raise ValueError("batch size, episode horizon and inventory limit must be positive")
        self.params = params
        self.n_envs = n_envs
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _observe(self) -> np.ndarray:
        obs = np.empty((self.n_envs, 2))
        obs[:, 0] = self.q / self.params.q_max
        obs[:, 1] = (self.params.T - self.t) / self.params.T
        return obs

    def reset(self) -> np.ndarray:
        self.t = 0
        self.S = np.full(self.n_envs, self.params.S0, dtype=float)
        self.q = np.zeros(self.n_envs, dtype=np.int64)
        self.X = np.zeros(self.n_envs)
        return self._observe()

    @property
    def wealth(self) -> np.ndarray:
        return self.X + self.q * self.S

    def step(self, quote_distances: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """Advance each row once using its bid and ask distances in ticks."""
        p = self.params
        if self.t >= p.T:
            raise RuntimeError("episode has terminated; call reset()")
        quotes = np.asarray(quote_distances, dtype=float)
        if quotes.shape != (self.n_envs, 2):
            raise ValueError("expected one (bid distance, ask distance) pair per market")
        if not ((quotes >= QUOTE_DISTANCES[0]) & (quotes <= QUOTE_DISTANCES[-1])).all():
            raise ValueError("quote distances must be finite and between one and three ticks")
        bid, ask = quotes.T

        n_buy = self.rng.poisson(p.lambda_buy, size=self.n_envs)
        n_sell = self.rng.poisson(p.lambda_sell, size=self.n_envs)
        ask_fills = self.rng.binomial(n_buy, np.exp(-p.k * ask))
        bid_fills = self.rng.binomial(n_sell, np.exp(-p.k * bid))
        # Both capacities use inventory at the start of the decision.
        ask_fills = np.minimum(ask_fills, self.q + p.q_max)
        bid_fills = np.minimum(bid_fills, p.q_max - self.q)

        old_wealth = self.wealth
        bid_price = self.S - p.tick_size * bid
        ask_price = self.S + p.tick_size * ask
        self.X = self.X - bid_fills * bid_price + ask_fills * ask_price
        self.q = self.q + bid_fills - ask_fills
        self.S = self.S + p.sigma * self.rng.normal(size=self.n_envs)
        self.t += 1
        reward = (self.wealth - old_wealth) - p.zeta * (self.q / p.q_max) ** 2
        done = self.t == p.T
        if done:
            reward -= p.c * np.abs(self.q)
        return self._observe(), reward, done

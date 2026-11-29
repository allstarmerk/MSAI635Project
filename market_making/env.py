"""Gymnasium wrapper around MarketSimulator (Section 2.5 of the interim report)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from market_making.simulator import MarketSimulator, SimulatorParams

QUOTE_DISTANCES = (1, 2, 3)
ACTIONS = [(d_bid, d_ask) for d_bid in QUOTE_DISTANCES for d_ask in QUOTE_DISTANCES]


class MarketMakingEnv(gym.Env):
    """Quote nine discrete distance pairs, or continuous distances in [1, 3] ticks per side."""

    metadata = {"render_modes": []}

    def __init__(self, params: SimulatorParams | None = None, seed: int | None = None,
                 *, continuous: bool = False):
        super().__init__()
        self.sim = MarketSimulator(params=params, seed=seed)
        self.action_space = (spaces.Box(1.0, 3.0, shape=(2,), dtype=np.float32) if continuous
                             else spaces.Discrete(len(ACTIONS)))
        self.observation_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim.seed(seed)
        state = self.sim.reset()
        return state.astype(np.float32), {}

    def step(self, action):
        if isinstance(self.action_space, spaces.Box):
            quote = np.asarray(action)
            if (quote.shape != (2,) or quote.dtype.kind not in "iuf"
                    or not ((quote >= self.action_space.low) & (quote <= self.action_space.high)).all()):
                raise ValueError("continuous action must be two finite bid/ask distances in [1, 3] ticks")
            d_bid, d_ask = quote
        else:
            d_bid, d_ask = ACTIONS[action]
        state, reward, done, info = self.sim.step(d_bid, d_ask)
        return state.astype(np.float32), reward, done, False, info

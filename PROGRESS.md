# Project Status — Stage 1 (Environment)

This file records the original Stage 1 handoff. See [README.md](README.md) for the current experiment and test commands.

## Context

 The goal is to create an environment, the simulator was already verified for cash/inventory accounting, Poisson arrival rates, fill-probability decay, and Brownian price increments.

Stage 1 scope = build the synthetic market environment and back up those Section 4 claims with actual code and tests  not the full RL training / baseline comparison, which is next phase work.

## What's built

- `market_making/simulator.py`  core synthetic market: Brownian mid-price, Poisson order arrivals, `exp(-k*d)` fill probability, inventory/cash accounting, hard inventory cap, quadratic inventory penalty, terminal liquidation cost. Parameters match the draft's table (S0=100, tick=0.01, λ=1/step, k=0.5, T=200, q_max=20, actions ∈ {1,2,3} ticks).
- `market_making/env.py`  Gymnasium wrapper, 9 discrete actions (d_bid, d_ask ∈ {1,2,3}).
- `market_making/baselines.py` — `FixedSpreadBaseline`, baseline required for stage 1. 
- `tests/test_simulator.py`  4 tests reproducing the exact verification claims from Section 4; all passing.
- `requirements.txt` + setup instructions in `README.md`.

## Verified (via `pytest tests/`)

- Cash/inventory accounting is exact.
- Empirical Poisson arrival rates match the specified λ.
- Fill probability decreases with quote distance, matching `exp(-k*d)`.
- Brownian price increments have ~zero mean and the expected variance.

# Stage 2 (Tabular RL + evaluation)

## Methodology decision

Q-learning (off-policy) and SARSA (on-policy) are implemented side by side and compared. Rationale: they differ in one line (`max_a' Q(s',a')` vs `Q(s',a')` of the action actually taken). SARSA's "safety" is about exploration during learning (cliff-walking effect); it is not financial risk aversion. Both maximize expected reward; inventory risk is controlled by the reward (ζ penalty + terminal liquidation cost). DDQN addresses maximization bias, not risk. PPO stays as the continuous-action extension (choice is driven by continuous vs discrete actions, not number of assets).

## What's built

- `market_making/agents.py`: `TabularAgent(method="q_learning"|"sarsa")`. State = (exact inventory q ∈ [-20,20], 10 time buckets), 9 actions, γ=1, ε-greedy decaying 1.0→0.05 over first half of training, visit-count learning rate `max(0.01, n^-0.6)` to average out noisy rewards.
- `market_making/evaluation.py`: per-episode PnL (after liquidation), RMS inventory, fill ratio, terminal |q|, liquidation cost, penalized return; summary with standard errors and Sharpe-like ratio.
- `run_experiment.py`: trains both agents, evaluates vs fixed-spread baseline on held-out seeds, ζ sweep, saves CSVs, Q-tables, policy heatmaps, learning curves, tradeoff plot.
- `tests/test_agents.py`: 5 tests (state indexing, Q-learning vs SARSA target, terminal update, PnL metric, agent beats baseline on RMS inventory).
- Simulator parameter `beta` renamed to `zeta` to match report eq. 12 and avoid clashing with the heuristic baseline's β.

## Scope (simplified)

Core project = simulator + fixed-spread baseline + tabular Q-learning/SARSA + evaluation + ζ sweep. This is complete once `run_experiment.py --zeta 0 0.01 0.1 1` results are in the report.

Remaining:
- Put results tables/plots from `results/` into report Sections 4-5.

Out of scope (listed as Future Work in the report):
- DQN — unnecessary; the state space (41 inventory levels × 10 time buckets) is small enough for a table.
- PPO / continuous quote distances.
- Inventory-aware heuristic baseline (eqs. 15-16) / Avellaneda-Stoikov benchmark.
- Robustness experiment (different σ, asymmetric order flow).

## Open item



## Repo state

`market_making/`, `tests/`, `requirements.txt`

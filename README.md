# MSAI635 Project IAMM in a Synthetic Market

## Overview

**Reinforcement Learning for Inventory Aware Market Making in a Synthetic Market**

This project studies whether learned bid/ask quotes improve the tradeoff between profitability and inventory exposure in a synthetic market. The simulator generates a Brownian mid-price, Poisson market orders and distance-dependent fills. Tabular Q-learning and SARSA choose among nine bid/ask distance pairs using integer inventory and bins of elapsed time. A NumPy DQN estimates the same nine action values using normalized inventory and time remaining. The fixed-spread baseline follows the mid-price at a distance of two ticks on each side.

Team: Johnathan Sheikh, Chenhongshu Yu, Yating Zhang (Group 14).

## Setup

Tested with Python 3.11. Create a virtual environment and activate it (`.venv\Scripts\activate` on Windows).

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Run a small experiment

```sh
python run_experiment.py --episodes 20 --eval-episodes 5 --seed 17 --out results/smoke
```

This smoke run trains both agents for 20 episodes each, saves and reloads their checkpoints, and evaluates the reloaded policies and baseline on the same five held-out seed values. Each episode has 200 steps. All market data is generated locally. Repeat the command with the same code and dependency versions to reproduce the model tables and metrics. Each invocation prints a new run directory under `results/smoke/`.

- `manifest.json` records the source revision and file hashes, dependency versions, simulator and agent settings, budgets and seeds.
- Each `zeta-*/` directory contains NPZ inference checkpoints and policy heatmaps. The heatmaps show bid distance, ask distance and their difference by inventory and elapsed time. Blank cells indicate unvisited states. The tabular agents break training ties randomly. During evaluation and plotting, all policies use the first maximizing action in the shared action order.
- `training_returns.csv` contains the penalized return for each training episode. `episodes.csv` records six metrics for each strategy and evaluation seed. `summary.csv` contains means and standard errors across evaluation episodes for each policy. The PnL mean/std ratio is computed across episodes. A zero-order episode has undefined fill ratio and is excluded from that metric's summary.

PnL is terminal mark-to-market wealth less the final liquidation charge and initial wealth. RMS inventory uses the inventory after each step. The penalized return equals PnL minus the sum of the quadratic inventory penalties. Comparing these quantities across only five episodes checks the pipeline. A performance study also needs independent training runs and a larger held-out evaluation.

Use `python run_experiment.py --help` for options. Supply multiple inventory penalties with `--zeta 0.0 0.1` to generate one subdirectory per setting.

To train and reload DQN and tabular Q-learning in a smoke test, run:

```sh
python run_experiment.py --methods q_learning dqn --dqn-learning-rate 0.001 --episodes 20 --eval-episodes 5 --seed 17 --out results/dqn-smoke
```

## Multi-seed comparison

The [default-market study](experiments/default_market/README.md) compares eight independent training runs per method on 1,000 shared held-out market seeds. The study includes the results, trained policies, episode data and commands for reproducing the comparison.

The [DQN study](experiments/dqn/README.md) compares DQN, tabular Q-learning and fixed-spread on a fresh market panel. Both studies report liquidated PnL, RMS inventory, fill ratio and the episode-level PnL mean/std ratio.

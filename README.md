# Inventory-Aware Market Making in a Synthetic Market

MSML 635 · Group 14 · Johnathan Sheikh, Chenhongshu Yu, Yating Zhang

Can a market maker earn spread revenue while holding less inventory? The simulator generates a Brownian mid-price, Poisson market orders and fills whose probability declines with quote distance. Tabular Q-learning, SARSA and a NumPy DQN learn to choose among nine bid/ask distance pairs using inventory and time. The fixed-spread baseline quotes two ticks on each side of the mid-price and requires no training.

## Setup

Run these commands from the repository root with Python 3.11. On Windows, use `.venv\Scripts\activate` to activate the environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Live demo

With the project environment active, run one command from the repository root.

```sh
python run_demo.py
```

A local browser page opens and plays 200 trading decisions side by side. It loads the archived DQN trained with seed 101 and simulates both policies when a market is loaded. At every decision the simulator checks that their mid-prices and incoming buy/sell order counts match. Their quotes determine their own fills. All assets and model weights are included in the repository.

Pause, advance one decision, or drag the timeline to inspect a fill. Both price charts use the same scale. Green upward triangles mark purchases at the bid, and orange downward triangles mark sales at the ask. Inventory is shown after fills, including the residual position at the last step. PnL uses the closing mid-price and deducts the liquidation fee once at the end.

The default market (seed 4,000,000) ends at liquidated PnL **2.939113** for DQN and **0.676469** for fixed spread. Change the market seed and select **Load market** to replay another path. Use the [multi-seed study](experiments/dqn/README.md) for performance comparisons. The small charts show the outcome on the selected path.

The terminal prints the local URL. Use `python run_demo.py --no-browser` to open it yourself, or `--seed 4000001` to start on a different market. Press Ctrl+C in the terminal to stop the server.

## Train, reload and evaluate four strategies

```sh
python run_experiment.py --methods q_learning sarsa dqn --dqn-learning-rate 0.001 --episodes 20 --eval-episodes 5 --seed 17 --out results/smoke
```

The runner trains each learner for 20 episodes, saves the three checkpoints, reloads them and evaluates the four strategies on the same five held-out markets. Each episode lasts 200 steps. All market data is generated locally. This small run checks the experiment pipeline. The multi-seed studies below provide the performance estimates.

Omitting `--methods` runs Q-learning, SARSA and the fixed-spread baseline. The learners share the training market seed (`--seed`) and use `--seed + 1` for agent randomness. By default the held-out market seeds start at 1,000,000 across training runs. Set `--eval-seed-start` to choose another panel. To compare several inventory penalties, add `--zeta 0 0.03 0.1`. See `python run_experiment.py --help` for the full options.

### Where to find results

Each invocation prints its own completed `run-*/` directory under `--out`. Use this directory to reproduce or share a run. Repeating the command creates a new directory.

| Inside a completed run | Contents |
| --- | --- |
| `manifest.json` | Code revision and hashes, package versions, market and agent settings, budgets and seeds |
| `zeta-*/` | For each learner, an NPZ checkpoint and a heatmap of bid distance, ask distance and their difference by inventory and time. Blank cells indicate states unvisited during training. |
| `zeta-*/training_returns.csv`, `episodes.csv`, `summary.csv` | Training return by episode, held-out outcomes by strategy and market seed, and strategy means and standard errors for that penalty |
| `learning_curves.png`, `tradeoff.png` | Smoothed training returns and mean liquidated PnL versus RMS inventory across the requested penalties |
| `summary.csv`, `episodes.csv` | Combined tables across the requested penalties, identified by `zeta` |

For compatibility with the original runner, the latest summary tables, plots and tabular model files are also available directly under `--out`. The combined tables use the original name `fixed_spread_2` for the two-tick baseline. The per-penalty tables use `fixed_spread` for the same policy.

PnL includes the terminal liquidation charge. RMS inventory measures post-trade inventory exposure in asset units. Fill ratio is the fraction of arriving orders executed, with zero-order episodes excluded from its mean. The Sharpe-like statistic divides mean liquidated PnL by its standard deviation across markets. Penalized return deducts the quadratic inventory penalties from PnL.

## Replay one saved policy

Run this Python example from the repository root in the same environment. It loads the DQN trained with market seed 101 from the formal study archive. Both strategies trade on the first held-out market of that study.

```python
from io import BytesIO
from zipfile import ZipFile

from market_making.baselines import FixedSpreadBaseline
from market_making.dqn import DQNAgent
from market_making.evaluation import run_episode
from market_making.simulator import SimulatorParams

with ZipFile("experiments/dqn/runs.zip") as archive:
    model = archive.read("final/run-seed-101/zeta-0.1/dqn.npz")
dqn = DQNAgent.load(BytesIO(model))

for name, policy in [("DQN", dqn), ("Fixed spread", FixedSpreadBaseline(2))]:
    metrics = run_episode(policy, SimulatorParams(), seed=4_000_000)
    print(name, round(metrics["pnl"], 6))
```

The recorded PnL on this market rounds to 2.939113 for DQN and 0.676469 for fixed spread. Use the study tables to compare average performance.

## Multi-seed comparison

The policy analyses show how the trained models [change their quotes with inventory](experiments/dqn/policy/README.md) and how much they [actually buy or sell in each inventory range](experiments/dqn/policy/fills/README.md).

The [default-market study](experiments/default_market/README.md) compares eight independent training runs per method on 1,000 shared held-out market seeds. The study includes the results, trained policies, episode data and commands for reproducing the comparison.

The [DQN study](experiments/dqn/README.md) compares DQN, tabular Q-learning and fixed-spread on a fresh market panel. Both studies report liquidated PnL, RMS inventory, fill ratio and the episode-level PnL mean/std ratio.

The [five-strategy inventory study](experiments/inventory_study/README.md) adds an inventory threshold selected on separate development markets. It compares the rule, fixed-spread, Q-learning, SARSA and DQN on the same 1,000 held-out markets.

The PPO extension compares nine discrete quote pairs with continuous bid and ask distances of one to three ticks. Both variants share the DQN study's 1,000 held-out markets with DQN and fixed spread. [Results, small training example and archived-model replay](experiments/ppo/README.md)

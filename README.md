# Inventory-Aware Market Making in a Synthetic Market

MSML 635 · Group 14 · Johnathan Sheikh, Chenhongshu Yu, Yating Zhang

Can a market maker earn spread revenue while holding less inventory? The simulator generates a Brownian mid-price, Poisson market orders and fills whose probability declines with quote distance. Tabular Q-learning, SARSA and a NumPy DQN learn to choose among nine bid/ask distance pairs using inventory and time. The fixed-spread baseline quotes two ticks on each side of the mid-price and requires no training.

## Setup

Use Python 3.11 (Python 3.14 also works). The work currently lives on `DevBranch`; skip the `git checkout DevBranch` line once it is merged into `main`.

### Already have the project on this computer? Start here

Skip the first-time setup. Open a terminal in the project folder (the one containing `README.md` and `.venv`), update the code, and activate the existing environment. The last command should report `83 passed`.

**Windows (PowerShell)**

```powershell
git checkout DevBranch
git pull
.venv\Scripts\Activate.ps1
python -m pytest -q tests
```

**macOS / Linux (Terminal)**

```sh
git checkout DevBranch
git pull
source .venv/bin/activate
python -m pytest -q tests
```

If `requirements.txt` changed in the pull, also run `python -m pip install -r requirements.txt`. Then continue with [Step-by-step commands](#step-by-step-commands).

### First time on a new computer

Download the project, create the environment and install the packages. The last command should report `83 passed`.

**Windows (PowerShell)**

```powershell
git clone https://github.com/allstarmerk/MSAI635Project.git
cd MSAI635Project
git checkout DevBranch
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests
```

If PowerShell reports that running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and activate again.

**macOS / Linux (Terminal)**

```sh
git clone https://github.com/allstarmerk/MSAI635Project.git
cd MSAI635Project
git checkout DevBranch
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Every time you open a new terminal window, `cd` into the project folder and activate the environment again (`.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on macOS) before running anything below.

## Step-by-step commands

Run every command from the repository root with the environment active. Single-line commands are the same on Windows and macOS. Where the shells differ, both versions are shown. Outputs go to `results/`, which Git ignores.

Only the live demo opens a window by itself. The other steps print a short summary in the terminal and save charts (`.png`) and tables (`.csv`) under `results/`; each step lists what to open. To open a file or folder from the terminal, type `start` before its path on Windows or `open` on macOS (`xdg-open` on Linux). Charts open in the image viewer, tables in Excel or Numbers, and folders in File Explorer or Finder.

**1. Live demo** (opens a browser page; press Ctrl+C in the terminal to stop)

```sh
python run_demo.py
```

**2. Quick training run** (about 5 seconds; trains Q-learning, SARSA and DQN for 20 episodes and compares them with the fixed spread)

```sh
python run_experiment.py --methods q_learning sarsa dqn --dqn-learning-rate 0.001 --episodes 20 --eval-episodes 5 --seed 17 --out results/smoke
```

View the results (Windows, then macOS):

```powershell
start results\smoke\learning_curves.png
start results\smoke\policy_dqn_zeta0.1.png
start results\smoke\summary.csv
```

```sh
open results/smoke/learning_curves.png
open results/smoke/policy_dqn_zeta0.1.png
open results/smoke/summary.csv
```

The terminal also prints the results table. `learning_curves.png` shows training progress, each `policy_*.png` heatmap shows the quotes an agent chose by inventory and time, and `summary.csv` holds the table. These files show the most recent run; every run is also kept in its own `results/smoke/run-*` folder.

**3. Rebuild the DQN study tables from the saved models** (the summary matches `experiments/dqn/strategy_means.csv`)

Windows (PowerShell):

```powershell
python -m zipfile -e experiments/dqn/runs.zip results/dqn-replay
python compare_runs.py --out results/dqn-replay/summary --paired-reference q_learning (Get-ChildItem -Directory results/dqn-replay/final/run-*).FullName
python plot_comparison.py results/dqn-replay/summary --out results/dqn-replay/summary/comparison.png
```

macOS / Linux:

```sh
python -m zipfile -e experiments/dqn/runs.zip results/dqn-replay
python compare_runs.py --out results/dqn-replay/summary --paired-reference q_learning results/dqn-replay/final/run-*
python plot_comparison.py results/dqn-replay/summary --out results/dqn-replay/summary/comparison.png
```

View the results (Windows, then macOS):

```powershell
start results\dqn-replay\summary\comparison.png
start results\dqn-replay\summary\strategy_means.csv
```

```sh
open results/dqn-replay/summary/comparison.png
open results/dqn-replay/summary/strategy_means.csv
```

`comparison.png` charts each strategy against the fixed spread. `strategy_means.csv` has the averages, and `contrasts.csv` in the same folder has the differences with 95% intervals.

**4. Five-strategy inventory study** (about 20 seconds; selects the threshold rule, then replays all five strategies on 1,000 held-out markets)

```sh
python study_threshold.py --out results/five-strategy/threshold_validation.csv
python run_inventory_study.py --out results/five-strategy --threshold-table results/five-strategy/threshold_validation.csv --workers 4
python summarize_inventory_study.py results/five-strategy/episodes.csv.gz --out results/five-strategy/summary
```

View the results (Windows, then macOS):

```powershell
start results\five-strategy\summary\strategy_means.csv
start results\five-strategy\summary\contrasts.csv
```

```sh
open results/five-strategy/summary/strategy_means.csv
open results/five-strategy/summary/contrasts.csv
```

This study saves tables only. `strategy_means.csv` compares the five strategies and `contrasts.csv` gives the paired differences with 95% intervals. `results/five-strategy/threshold_validation.csv` shows how the threshold was chosen.

**5. PPO: score the saved models** (prints the same table as `experiments/ppo/strategy_means.csv`)

```sh
python run_ppo_study.py evaluate --out results/ppo-replay --workers 4
```

View the results (Windows, then macOS):

```powershell
start results\ppo-replay\strategy_means.csv
start results\ppo-replay\paired_differences.csv
```

```sh
open results/ppo-replay/strategy_means.csv
open results/ppo-replay/paired_differences.csv
```

The terminal also prints the strategy table. `paired_differences.csv` gives the PPO comparisons with 95% intervals.

**6. Full retraining for Q-learning, SARSA and DQN** (optional; 8 training seeds × 5,000 episodes on the DQN study's 1,000 held-out markets; several minutes)

Windows (PowerShell):

```powershell
foreach ($seed in 101,201,301,401,501,601,701,801) {
    python run_experiment.py --methods q_learning sarsa dqn --dqn-learning-rate 0.001 --seed $seed --episodes 5000 --eval-episodes 1000 --eval-seed-start 4000000 --out results/full
}
python compare_runs.py --out results/full/summary (Get-ChildItem -Directory results/full/run-*).FullName
python plot_comparison.py results/full/summary --out results/full/summary/comparison.png
```

macOS / Linux:

```sh
for seed in 101 201 301 401 501 601 701 801; do
    python run_experiment.py --methods q_learning sarsa dqn --dqn-learning-rate 0.001 --seed "$seed" --episodes 5000 --eval-episodes 1000 --eval-seed-start 4000000 --out results/full
done
python compare_runs.py --out results/full/summary results/full/run-*
python plot_comparison.py results/full/summary --out results/full/summary/comparison.png
```

The Q-learning, DQN and fixed-spread results reproduce `experiments/dqn/strategy_means.csv` exactly.

View the results (Windows, then macOS):

```powershell
start results\full\summary\comparison.png
start results\full\summary\strategy_means.csv
start results\full\summary\contrasts.csv
```

```sh
open results/full/summary/comparison.png
open results/full/summary/strategy_means.csv
open results/full/summary/contrasts.csv
```

`per_training_seed.csv` in the same folder lists each of the eight training runs separately.

**7. Full PPO retraining** (optional; both PPO variants, 8 seeds × 5,000 episodes)

```sh
python run_ppo_study.py train --archive results/ppo-full/models.zip --workers 8
python run_ppo_study.py evaluate --archive results/ppo-full/models.zip --out results/ppo-full/eval --workers 8
```

Continuous PPO reproduces the published table exactly. Discrete PPO can differ slightly with other Python or NumPy versions (the published run used Python 3.11.2 and NumPy 2.4.6), with similar averages.

View the results (Windows, then macOS):

```powershell
start results\ppo-full\eval\strategy_means.csv
start results\ppo-full\eval\paired_differences.csv
```

```sh
open results/ppo-full/eval/strategy_means.csv
open results/ppo-full/eval/paired_differences.csv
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

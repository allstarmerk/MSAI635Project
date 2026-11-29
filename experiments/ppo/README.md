# Continuous and discrete PPO on the synthetic market

How do fractional quote distances change liquidated PnL and inventory risk? The discrete PPO policy chooses one of the original nine bid/ask pairs. Continuous PPO chooses each side's distance anywhere from one to three ticks. Both use normalized inventory and time remaining, the same 200-step market, and the same reward with inventory penalty 0.1 and a terminal liquidation charge.

## Results

Continuous PPO earned 0.077 more cash units per episode than discrete PPO on average. All eight training seeds showed a positive PnL difference. Mean RMS inventory rose by 0.100 units. Seven of the eight seed pairs showed this increase. The paired pointwise 95% intervals were [+0.052, +0.102] for liquidated PnL and [+0.012, +0.216] for RMS inventory. With the project's quadratic inventory penalty, continuous PPO also gained 0.058 in mean penalized return [+0.036, +0.081]. [Paired differences](paired_differences.csv)

| Strategy | Liquidated PnL | RMS inventory (units) | Fill rate | Sharpe-like ratio |
| --- | ---: | ---: | ---: | ---: |
| Fixed spread (2, 2) | 2.811 | 7.045 | 36.60% | 2.512 |
| DQN | 2.618 | 3.781 | 38.89% | 4.470 |
| Discrete PPO | 2.727 | 1.774 | 35.29% | 7.658 |
| Continuous PPO | 2.803 | 1.874 | 35.07% | 7.628 |

Relative to fixed spread, continuous PPO reduced mean RMS inventory by 73.4%. The observed PnL difference was −0.008 cash units, with a 95% interval from −0.073 to +0.057. This panel leaves the direction of the PnL difference uncertain. On the common nine actions, discrete PPO earned 0.108 more than DQN [+0.053, +0.166] and held 2.007 fewer RMS inventory units [−2.724, −1.309]. [Strategy means](strategy_means.csv) · [Paired differences](paired_differences.csv)

PnL includes the liquidation charge. RMS inventory uses inventory after each step. Fill rate is the mean episode fraction of arriving units that filled. Each policy's Sharpe-like ratio is mean liquidated PnL divided by its sample standard deviation across markets, without annualization. The table equally weights trained policies. The intervals resample training-seed pairs and held-out markets on separate axes, with 4,000 bootstrap draws.

## Experiment and interpretation

Each PPO variant uses the same eight training seeds as DQN. Each fit runs for 5,000 complete episodes, or one million decisions. Training uses 32 parallel markets with the scalar simulator's transition law. PPO and DQN can encounter different training paths. Evaluation loads the checkpoints into the original scalar simulator. Every policy sees the same 1,000 mid-price and incoming-order paths from the DQN milestone. Quotes determine fills and inventory on those paths. This is a previously used held-out benchmark. The PPO settings and primary comparison were specified before scoring. [Protocol](PROTOCOL.md)

Both PPO variants use the clipped surrogate objective, a shared two-layer actor–critic network, generalized advantage estimates and Adam. The discrete actor learns a categorical distribution over quote pairs. The continuous actor learns a diagonal Gaussian and maps each sampled coordinate to a distance with `2 + tanh(z)`. Evaluation uses the discrete mode or the transformed Gaussian mean. The primary comparison therefore includes the action set, the exploration distribution and how a deterministic quote is read from each policy. DQN is an existing reference trained with the same interaction budget and its own development-selected settings. [PPO paper](https://arxiv.org/abs/1707.06347) · [Implementation](../../market_making/ppo.py)

## Quotes at small inventories

At step 100, all eight continuous policies increased their bid distance and decreased their ask distance at each step from inventory −1 to 0 to +1. With one unit short, all eight placed the bid closer to mid-price than the ask. With one unit long, all eight placed the ask closer. The discrete models showed the same inventory-reducing asymmetry in seven of eight models at −1 and six of eight at +1. The others quoted equal distances at the respective inventory.

The following are the actual paired quotes from the first training seed (101), rounded to three decimals. A smaller distance makes that side more likely to fill. At larger inventories, both methods used strong asymmetry. At −10 and +10, this continuous policy's quotes were within 0.008 ticks of the respective discrete pairs (1, 3) and (3, 1). These are queries of the frozen policies at specified states. [All checkpoint quotes](midpoint_quotes.csv)

| Inventory | Discrete bid | Discrete ask | Continuous bid | Continuous ask |
| ---: | ---: | ---: | ---: | ---: |
| −1 | 2 | 3 | 1.582 | 2.733 |
| 0 | 2 | 2 | 2.140 | 2.379 |
| +1 | 3 | 1 | 2.622 | 1.858 |

## Reproduce

Run the commands from the repository root with the project environment active.

### Small training and reload check

Train each PPO variant for four episodes with two parallel markets. The second command loads these two checkpoints and evaluates them alongside the seed-101 DQN and fixed spread on five shared markets. This produces 20 policy–market episodes. Use the full study below for performance estimates.

```sh
python run_ppo_study.py train --seeds 101 --episodes 4 --n-envs 2 --workers 1 --archive results/ppo-smoke/models.zip
python run_ppo_study.py evaluate --archive results/ppo-smoke/models.zip --eval-episodes 5 --workers 1 --out results/ppo-smoke/replay
```

### Replay the published comparison

The following command evaluates all 16 archived PPO policies, the eight DQN policies and fixed spread on the 1,000 study markets. The DQN policies come from the [original milestone archive](../dqn/runs.zip).

```sh
python run_ppo_study.py evaluate --out results/ppo-replay --workers 4
```

### Repeat the full training

Each training run starts from a fresh initialization. Saved checkpoints restore weights for evaluation. Use a separate output directory for new models and results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python run_ppo_study.py train --archive results/ppo-repeat/models.zip --workers 4
python run_ppo_study.py evaluate --archive results/ppo-repeat/models.zip --out results/ppo-repeat --workers 4
```

The [PPO archive](models.zip) includes inference checkpoints, training returns for each episode, optimizer settings, interaction counts, source hashes and package information. The [evaluation record](evaluation.json) identifies both model archives and the market-path hash. The [episode data](episodes.csv.gz) and [per-seed metrics](per_seed.csv) support recalculation of the strategy summaries.

All 16 fits completed 628 rollout updates and 17,504 Adam updates. Repeating both seed-101 fits with Python 3.11.2 and NumPy 2.4.6 reproduced the exact checkpoint files and all 5,000 training returns per method. Across the 25,000 scored episodes, the market-path hashes agreed for every policy. Six episode metrics for the 9,000 DQN and fixed-spread replays matched the DQN milestone archive within an absolute tolerance of 1e−10.

As an independent check, direct calls to the original episode evaluator reproduced all six metrics for seven markets per policy (175 episodes). Reloading the policies reproduced all 125 listed quotes. Recalculating the strategy means and paired intervals from the saved episode rows reproduced the published tables.

OpenAI Codex assisted with the PPO implementation, simulator updates, tests, study runner and experimental analysis.

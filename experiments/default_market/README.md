# Inventory and profitability in the default synthetic market

## Results

Across all eight training seeds, both learned strategies held less inventory and earned less liquidated PnL than fixed-spread on the held-out markets. Q-learning reduced mean episode RMS inventory by 35.9% at a 6.8% PnL cost. SARSA reduced it by 71.7% at a 5.2% PnL cost. Under the prespecified inventory penalty of 0.1, SARSA had the highest mean penalized return. PnL uses cash units per 200-step episode.

| Strategy | Liquidated PnL | RMS inventory (units) | Fill ratio | Episode PnL mean/std | Mean final absolute inventory (units) | Penalized return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-spread | 2.837 | 7.163 | 36.37% | 2.479 | 8.622 | −0.265 |
| Q-learning | 2.645 | 4.591 | 38.90% | 3.797 | 4.447 | 1.478 |
| SARSA | 2.690 | 2.029 | 35.71% | 6.879 | 1.653 | 2.450 |

| Difference from fixed-spread | Mean PnL difference (approx. 95% interval) | Mean RMS inventory difference (approx. 95% interval) |
| --- | ---: | ---: |
| Q-learning | −0.192 [−0.256, −0.130] | −2.571 [−2.928, −2.193] |
| SARSA | −0.147 [−0.215, −0.080] | −5.133 [−5.334, −4.933] |

For SARSA, mean RMS inventory was 5.07 to 5.22 units lower than fixed-spread across the eight training runs. Q-learning showed more variation, with reductions from 1.88 to 3.25 units. The fixed-spread policy earned the highest average cash PnL. Choosing among the policies depends on the value placed on the measured reduction in inventory exposure. These estimates cover one symmetric synthetic market and one training budget.

![Held-out PnL and RMS inventory across eight training seeds](comparison.png)

Full precision and uncertainty estimates are available in the [strategy means](strategy_means.csv), [individual training runs](per_training_seed.csv) and [paired differences](contrasts.csv).

## Study design

The question is whether the inventory reduction seen in the smoke run persists across training runs, and how much liquidated PnL that reduction costs. The market, learning hyperparameters, methods and budgets below were selected before examining evaluation outcomes.

| Setting | Value |
| --- | --- |
| Strategies | Fixed-spread at two ticks per side, tabular Q-learning, tabular SARSA |
| Market | Simulator defaults, 200 steps, symmetric order flow, inventory cap of 20 |
| Objective | Inventory penalty coefficient 0.1, liquidation charge of one tick per unit |
| Learning | 5,000 episodes per method per seed, 10 time bins, existing exploration and learning-rate schedules |
| Training market seeds | 101, 201, 301, 401, 501, 601, 701, 801 |
| Action-selection seeds during training | Each training market seed plus one |
| Held-out evaluation seeds | 2,000,000 through 2,000,999 inclusive, shared across all policies |

The primary outcomes are liquidated episode PnL in price units and post-trade RMS inventory in asset units. Fill ratio measures the share of incoming orders filled. Absolute final inventory, liquidation charge and cumulative penalized return provide additional context. All eight policies trained by each algorithm are included with equal weight. The fixed-spread policy has one set of 1,000 outcomes.

For each policy, `pnl_sharpe` divides its mean liquidated episode PnL by the sample standard deviation of those outcomes across the 1,000 held-out markets (`ddof=1`). This dimensionless, unannualized ratio summarizes episode-to-episode profitability relative to its variability. Each strategy's reported value gives equal weight to the individual policy ratios. A single market or constant PnL leaves the ratio undefined. The strategy mean uses the defined ratios and is blank when there are none. The `n_pnl_sharpe_policies` column reports the number used. All 17 unique policies had a defined ratio here.

For each of the six per-episode metrics, subtract the fixed-spread result at the same evaluation seed. Report the mean difference, the standard deviation of the eight training-run mean differences, and the standard error across the 1,000 market seeds after averaging over trained policies. Approximate 95% percentile intervals resample both training runs and evaluation seeds independently, keeping each sampled market seed together across strategies (4,000 replicates, RNG seed 635). These are pointwise intervals. The shared evaluation seeds define the pairing. The simulator uses a single random generator, so exact common exogenous paths across arbitrary configurations are not assumed.

Profitability is reported as a measured PnL difference and percentage of baseline PnL. No economic equivalence margin or tolerance for forgone PnL has been specified. The held-out panel is reserved for this fixed comparison.

## Replay verification

The experiment used commit `308ded7`. Replaying the 16 saved models and the fixed-spread policy on every evaluation seed reproduced all six stored episode metrics. For every trained policy and evaluation seed, the sequence of mid-prices and incoming buy/sell counts matched the fixed-spread trajectory at all 200 steps. Each checkpoint recorded 1,000,000 training updates. Across the 17,000 unique evaluation episodes, the largest absolute discrepancy between penalized return and liquidated PnL less the accumulated inventory penalties was below 3 × 10⁻¹⁴.

## Reproduce the comparison

From the repository root with the virtual environment active, regenerate the tables and figure from the saved policies' episode data. The [run archive](runs.zip) contains all 16 trained checkpoints, training returns, policy heatmaps, evaluation episodes and manifests from the original runs.

```sh
mkdir -p results
study_dir=$(mktemp -d results/default-market-XXXXXXXX)
python -m zipfile -e experiments/default_market/runs.zip "$study_dir"
python compare_runs.py --out "$study_dir/summary" "$study_dir"/run-*
python plot_comparison.py "$study_dir/summary" --out "$study_dir/summary/comparison.png"
```

To repeat training and evaluation from scratch, create a fresh directory and run the following commands. Each manifest records the exact package versions and source-file hashes used for that run.

```sh
mkdir -p results
study_dir=$(mktemp -d results/default-market-XXXXXXXX)
for seed in 101 201 301 401 501 601 701 801; do
    python run_experiment.py --seed "$seed" --eval-seed-start 2000000 \
        --episodes 5000 --eval-episodes 1000 --time-bins 10 --zeta 0.1 --out "$study_dir"
done
python compare_runs.py --out "$study_dir/summary" "$study_dir"/run-*
python plot_comparison.py "$study_dir/summary" --out "$study_dir/summary/comparison.png"
```

# Inventory and profitability in the default synthetic market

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

The primary outcomes are liquidated episode PnL in price units and post-trade RMS inventory in asset units. Fill ratio, absolute final inventory, liquidation charge and cumulative penalized return provide additional context. All eight policies trained by each algorithm are included with equal weight. The fixed-spread policy has one set of 1,000 outcomes.

For each metric, subtract the fixed-spread result at the same evaluation seed. Report the mean difference, the standard deviation of the eight training-run mean differences, and the standard error across the 1,000 market seeds after averaging over trained policies. Approximate 95% percentile intervals resample both training runs and evaluation seeds independently, keeping each sampled market seed together across strategies (4,000 replicates, RNG seed 635). These are pointwise intervals. The shared evaluation seeds define the pairing. The simulator uses a single random generator, so exact common exogenous paths across arbitrary configurations are not assumed.

Profitability is reported as a measured PnL difference and percentage of baseline PnL. No economic equivalence margin or tolerance for forgone PnL has been specified. The held-out panel is reserved for this fixed comparison.

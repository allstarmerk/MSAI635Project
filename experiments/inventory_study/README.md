# Five quoting strategies on the same held-out markets

How much inventory risk can a dealer remove with a simple quoting rule, and how much profit does it give up? We compare two deterministic baselines with eight saved policies for each of Q-learning, SARSA and DQN. Every policy trades on the same 1,000 symmetric markets at inventory penalty ζ = 0.1.

## Results

| Strategy | Liquidated PnL | RMS inventory | Fill ratio | Sharpe-like ratio | Penalized return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed spread | 2.829 | 7.200 | 36.51% | 2.681 | −0.300 |
| Inventory threshold | 2.771 | 1.850 | 38.72% | 7.778 | 2.594 |
| Q-learning | 2.631 | 4.577 | 38.97% | 3.760 | 1.478 |
| SARSA | 2.704 | 2.005 | 35.90% | 7.032 | 2.479 |
| DQN | 2.630 | 3.775 | 38.91% | 4.625 | 1.835 |

Fixed spread earned the highest mean cash PnL. The threshold rule lowered mean RMS inventory by 74.3% while giving up an estimated 0.058 cash units per episode. The pointwise 95% paired interval for the PnL difference (threshold minus fixed spread) ranges from −0.120 to +0.003, so the direction of the cash difference remains uncertain. The corresponding RMS inventory difference was −5.350 units, with interval [−5.551, −5.143].

SARSA came closest to the threshold rule among the three learners. The threshold rule earned 0.067 more cash units per episode than SARSA [0.052, 0.082] and held 0.155 fewer RMS inventory units [0.109, 0.200]. All three learners held less inventory and earned higher mean penalized returns than fixed spread on this market specification. [Strategy means](summary/strategy_means.csv) · [Paired differences and intervals](summary/contrasts.csv)

## Threshold selection and evaluation

Quote distances are in ticks from the mid-price, in (bid, ask) order. Fixed spread quotes (2, 2) at every inventory. The threshold rule keeps the total width at four ticks. At inventory +2 or higher it quotes (3, 1), making a sale more likely. At −2 or lower it quotes (1, 3), making a purchase more likely. Between these thresholds it quotes (2, 2).

We evaluated integer thresholds 1 through 20 on 500 development markets with seeds 5,000,000 through 5,000,499. The selection criterion was the highest mean penalized return, with exact ties going to the smaller threshold. Threshold two won with a mean of 2.578. We then froze it for the held-out comparison. [Development scores](threshold_validation.csv)

The final evaluation uses market seeds 6,000,000 through 6,000,999. Each episode starts flat, lasts 200 steps and caps inventory at ±20 units. Market buy and sell orders each arrive at a mean rate of one per step. The three learned methods use the existing checkpoints trained for 5,000 episodes per fit at ζ = 0.1 with training market seeds 101, 201, …, 801. The two baselines each trade once per market. This gives 26,000 policy–market episodes. The replay checks that all 26 policies see identical mid-prices and incoming buy/sell counts at every step. [Checkpoint and market-path hashes](evaluation.json) · [Episode data](episodes.csv.gz)

PnL is cash profit after terminal liquidation costs. RMS inventory is the root mean square of the 200 post-trade inventories in each episode, in asset units. Fill ratio is the fraction of arriving units executed. Penalized return deducts the cumulative quadratic inventory penalty from liquidated PnL. For each policy, the unannualized Sharpe-like ratio divides mean episode PnL by its sample standard deviation across markets. We average each learner's policy-level estimates with equal weight across its eight fits. [Per-policy results](summary/per_training_seed.csv)

The pointwise 95% intervals use 4,000 bootstrap draws with seed 635. All comparisons retain market-seed pairing. For comparisons involving a learner, we also resample whole training-seed rows, pairing the same training seeds across learners. Between the two deterministic baselines, only the market seeds are resampled.

## Reproduction

Run the summary command from the repository root to rebuild the tables from the saved episodes.

```sh
python summarize_inventory_study.py experiments/inventory_study/episodes.csv.gz --out results/inventory-summary
```

To repeat threshold selection and the full held-out replay, use the saved tabular and DQN checkpoints in the two earlier study archives. These commands generate the development table, replay the policies, verify the shared market path and summarize the results.

```sh
out=results/five-strategy-replay
python study_threshold.py --out "$out/threshold_validation.csv"
python run_inventory_study.py --out "$out" --threshold-table "$out/threshold_validation.csv" --workers 4
python summarize_inventory_study.py "$out/episodes.csv.gz" --out "$out/summary"
```

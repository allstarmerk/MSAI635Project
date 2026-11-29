# How the trained agents quote

When inventory was +10 halfway through the episode, all eight DQN policies quoted three ticks below the mid-price on the bid and one tick above it on the ask. This makes another purchase less likely and a sale more likely in the simulator. At inventory −10, all eight tilted their quotes toward buying, although only six chose the same pair. The tabular policies also usually tilted toward reducing inventory at these two states, with greater variation in the chosen distances.

## Bid and ask by inventory and time

![Mean greedy bid and ask distances for eight tabular policies and eight DQN policies](quote_heatmaps.png)

Each panel shows the mean distance in ticks on one side of the market. Each model contributes one greedy choice at each pre-trade state. An individual policy always chooses 1, 2 or 3 ticks. The horizontal axis counts down from 200 steps remaining to 1, the last decision before liquidation. The vertical axis shows inventory before quoting. The single-run fixed-spread reference quotes 2 ticks on both sides everywhere.

Colored cells require training coverage from all eight models of the method. For DQN, a visit means that exact inventory and step appeared in training. For tabular Q-learning, a visit is recorded for an inventory and a 20-step time bin, so its panels have ten time bands. Cells that fail the coverage check and impossible starting inventories are masked. A visit establishes that a state was encountered during training. Agreement across independently trained models is a separate measurement.

## Midpoint quotes

At elapsed step 100, 100 decisions remain. The table counts the **joint** pair selected by each model. For a pair `(bid, ask)`, the first number is ticks below the current mid-price and the second is ticks above. A larger distance makes a quote less aggressive. All eight models in each group had training coverage at their respective representation of the three states.

| Pre-trade inventory | Tabular Q-learning: most frequent pair (models out of 8) | DQN: most frequent pair (models out of 8) |
| ---: | --- | --- |
| −10 | (1, 2) × 4 | (1, 3) × 6 |
| 0 | (1, 3) × 2 and (3, 1) × 2 | (3, 1) × 2 and (3, 2) × 2 |
| +10 | (2, 1) × 3 and (3, 1) × 3 | (3, 1) × 8 |

At −10, six tabular policies favored buying and two quoted symmetrically. At +10, seven favored selling and one quoted symmetrically. At zero inventory, both methods had ties for the most common quote. For tabular Q-learning, the separate bid and ask means were both 1.875 ticks, yet only two of the eight policies quoted symmetrically. The [full midpoint vote counts](midpoint_quotes.csv) include the training seeds behind each pair.

## How often quotes tilt toward reducing inventory

Across the 6,872 nonzero-inventory states with coverage from **all 16 models**, we counted a quote as tilted toward reducing inventory when the bid distance exceeded the ask distance at positive inventory, or the ask distance exceeded the bid distance at negative inventory. Each state and training seed receives the same weight, giving 54,976 policy choices per method.

| Direction of quote tilt | Tabular Q-learning | DQN |
| --- | ---: | ---: |
| Toward reducing inventory | 50.20% | 84.70% |
| Symmetric | 26.40% | 9.84% |
| Away from reducing inventory | 23.40% | 5.46% |

The DQN models applied the inventory-reducing direction more consistently across this grid. These percentages describe the quotes a policy would post at the specified states. The frequency of visiting those states in trading and the subsequent fills are separate questions. [Direction counts](direction_summary.csv)

The [held-out market replay](fills/README.md) measures realized purchases and sales at the inventories each policy visited, including states near the two inventory limits.

## Reproduce

From the repository root with the project environment active, run the following command. It reads the 16 inference checkpoints under `final/` in the [DQN study archive](../runs.zip), with training seeds 101, 201, 301, 401, 501, 601, 701 and 801.

```sh
python analyze_quotes.py --archive experiments/dqn/runs.zip --out experiments/dqn/policy
```

# Realized buying and selling by inventory

Both learned strategies bought back moderate short positions and sold down moderate long positions on the held-out markets. All eight checkpoints of each method had this direction in both bands. At inventories of +6 to +15, DQN bought 16,306 units and sold 27,630 over 45,429 decisions. That works out to **24.93 units of net selling per 100 decisions**, compared with 13.66 for Q-learning and 0.94 for fixed-spread.

Positive values indicate net buying and negative values indicate net selling. All three columns use asset units per 100 decisions.

| Pre-trade inventory | DQN | Q-learning | Fixed-spread |
| --- | ---: | ---: | ---: |
| −20 | +41.18 | +38.78 | +35.90 |
| −19 to −16 | +30.07 | +3.88 | +1.83 |
| −15 to −6 | +19.00 | +18.37 | +0.30 |
| −5 to −1 | +1.51 | −1.23 | −0.25 |
| 0 | −3.19 | −3.83 | +0.74 |
| +1 to +5 | −10.11 | −1.26 | −0.32 |
| +6 to +15 | −24.93 | −13.66 | −0.94 |
| +16 to +19 | No visits | −5.35 | −2.50 |
| +20 | No visits | −43.91 | −37.38 |

![Realized net units per 100 decisions and number of decisions for each strategy at nine inventory bands](inventory_flow.png)

The small short positions show why the inventory bands matter. At −5 to −1, DQN bought a net 1.51 units per 100 decisions with five of eight checkpoints net buying. Q-learning sold a net 1.23, adding to the short position on average. At +1 to +5, all eight DQN checkpoints net sold.

## Near and at the limits

- **Lower side.** At −19 to −16, DQN bought 344 units and sold 169 over 582 decisions. Five of eight checkpoints visited the band, across 62 distinct markets. All five net bought. At exactly −20, DQN bought 14 units and sold zero over only 34 decisions on seven markets. One checkpoint contributed 31 of those decisions.
- **Upper side.** Across 1.6 million DQN decisions, none began at +16 through +20, so the DQN selling rate in that range is unobserved. Q-learning reached +16 to +19 for 3,980 decisions on 171 markets. Five of its eight checkpoints net sold there. At +20, Q-learning sold 220 units and bought zero over 501 decisions.
- **Fixed-spread.** Net flow was close to zero in the moderate bands. At the hard limits it bought 359 units and sold zero over 1,000 decisions at −20, and sold 314 units and bought zero over 840 decisions at +20. The one-sided flow at a limit follows directly from the simulator's inventory constraint.

## How to read the replay

Each of the eight final DQN policies, eight final tabular Q-learning policies and the two-tick fixed-spread policy starts flat on the same 1,000 held-out markets (seeds 4,000,000 through 4,000,999). Each episode lasts 200 decisions. We group a decision by inventory **before** the quote and count actual units bought at the bid and sold at the ask.

The replay checks incoming buy and sell order counts and the mid-price against the fixed policy at every step. It reconciles buys less sales to the inventory change each step and reproduces the six archived metrics for all 17,000 policy–market episodes.

Net units per 100 decisions equals `100 × (bid fills − ask fills) / decisions` within each inventory band. The denominator includes steps with no fills and steps where purchases and sales offset. The last quote counts like any other. The simulator charges for liquidating residual inventory after that quote, and that charge adds no bid or ask fills.

The two near-limit bands start at 80% of the 20-unit inventory limit and end one unit short of it. We group the remaining nonzero inventories by magnitude (1–5 and 6–15 units), keeping zero and each exact limit separate. The learned-strategy rates pool the decisions across all eight checkpoints. A model that visits a band more often contributes more observations there.

At +20 the simulator rejects every bid fill, and at −20 it rejects every ask fill. A batch can also be partially clipped near a limit when it exceeds the remaining capacity. Fixed-spread uses symmetric quotes everywhere, so its near-limit flow gives an empirical reference for this mechanical effect. Each strategy's rate averages over its own visits within the band, including their times and exact inventories.

The [pooled counts](flow_by_inventory.csv) include buy and sell units, decisions, distinct markets and contributing policies in each band. A market counts once per strategy and band even when several checkpoints reach it. The [per-checkpoint counts](flow_by_seed.csv) show variation across training seeds. Empty rates indicate zero observed decisions. The fixed policy contributes one replay per market.

## Reproduce

Run from the repository root with the project environment active.

```sh
python analyze_inventory_flow.py --archive experiments/dqn/runs.zip --out experiments/dqn/policy/fills
```

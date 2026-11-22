# Deep Q-learning versus fixed-spread market making

## Results

On the fresh held-out panel, DQN reduced mean RMS inventory by 46.3% relative to fixed-spread, while mean liquidated PnL decreased by 6.9%. All eight DQN policies showed both effects. DQN earned 0.193 fewer cash units per 200-step episode on average. Its pointwise 95% interval for the PnL difference was −0.282 to −0.110. The corresponding difference in RMS inventory was −3.264 asset units, with an interval of −3.941 to −2.548.

| Strategy | Liquidated PnL | RMS inventory (units) | Fill rate | Sharpe-like ratio |
| --- | ---: | ---: | ---: | ---: |
| Fixed-spread | 2.811 | 7.045 | 36.60% | 2.512 |
| Tabular Q-learning | 2.639 | 4.623 | 38.95% | 3.637 |
| DQN | 2.618 | 3.781 | 38.89% | 4.470 |

Compared directly with tabular Q-learning, DQN's mean PnL difference was −0.021 (95% interval −0.089 to +0.049) and its mean RMS inventory difference was −0.841 (−1.712 to +0.103). Both intervals include zero. The DQN policies also varied appreciably across training seeds, with mean RMS inventory ranging from 2.59 to 5.20. These estimates support an inventory–profit tradeoff against fixed-spread while leaving the direction of the population differences against tabular Q-learning uncertain.

At the common inventory penalty, the mean penalized returns were −0.207 for fixed-spread, 1.450 for tabular Q-learning and 1.818 for DQN. The Sharpe-like ratios describe the dispersion of liquidated episode PnL and are unannualized. This study covers one symmetric market specification and one formal training budget. Use this table for comparisons on the new panel. The earlier tabular study used a different set of market seeds.

![Liquidated PnL and RMS inventory by training seed](comparison.png)

[Strategy means](strategy_means.csv) · [Per-training-seed metrics](per_training_seed.csv) · [Paired differences from fixed-spread](contrasts.csv) · [Paired differences from tabular Q-learning](learned_contrasts.csv)

The [quoting-policy analysis](policy/README.md) shows how the 16 saved models set bid and ask distances across inventories and time, with individual vote counts at the midpoint.

## Protocol

The primary comparison is DQN against fixed-spread in the default synthetic market. Tabular Q-learning provides a same-budget reference. All policies use the same nine quote pairs, step timing, inventory cap, liquidation fee and inventory penalty (`zeta=0.1`). The tabular agent uses 10 elapsed-time bins. DQN receives normalized inventory and the exact fraction of time remaining. The comparison therefore includes both the function approximator and its treatment of time.

Select between DQN learning rates 0.0005 and 0.001 using two development training seeds (11001 and 12001), 500 episodes per fit, and 200 shared validation seeds from 3,100,000 through 3,100,199. Select the rate with the higher mean validation penalized return, weighting each fitted policy equally. Use 0.0005 in the event of an exact tie. The formal experiment uses a separate panel starting at seed 4,000,000. The development panel, selection rule and formal evaluation panel were chosen before running the candidate policies.

Report mean liquidated PnL, post-trade RMS inventory, accepted fills divided by incoming orders, and an episode-level Sharpe-like ratio. The latter is each policy's mean liquidated PnL divided by its sample standard deviation across the held-out markets. Average the policy-specific ratios across training seeds. Report the fixed-spread policy once.

## Development and final configuration

Mean validation penalized return was 2.402582 at learning rate 0.0005 and 2.410170 at 0.001. The two development training seeds favored different rates individually. The selection rule chose **0.001** for the formal run. [Development results](development.csv)

The final design uses training market seeds 101, 201, 301, 401, 501, 601, 701 and 801, with agent seeds one greater in each case. Train Q-learning and DQN for 5,000 episodes per seed, one million environment steps per policy. Evaluate the saved checkpoints and the two-tick baseline on market seeds 4,000,000 through 4,000,999 inclusive. All fitted policies enter the comparison. Report per-seed estimates and pointwise 95% intervals for per-episode metric differences using the same crossed training-seed/market-seed bootstrap as the tabular experiment.

DQN uses a NumPy network with two 32-unit ReLU layers, nine action values, and an undiscounted objective. A 20,000-transition replay buffer supplies uniform minibatches of 64. Updates begin at 128 transitions, recur every 16 environment steps, and optimize Huber loss using Adam. The frozen target network is copied from the online network every 250 gradient updates. Both learners anneal epsilon from 1.0 to 0.05 across the first half of training, then keep it fixed. For evaluation, both use the first action with the largest estimated value.

## Reproduction

Formal runs used commit `6d0e7b4`. An independent replay checked all 17,000 policy/market episodes and exactly reproduced the six episode metrics and each policy's Sharpe-like ratio. On this panel all learned policies experienced the same sequence of mid-prices and incoming order counts as the fixed-spread policy at every step. The eight retrained tabular Q-tables and their training returns matched the original milestone checkpoints. Each DQN run made 62,493 minibatch updates in its one million environment steps.

From the repository root, activate the project environment and extract the [run archive](runs.zip). The four development runs and eight formal runs each contain a manifest, training returns, raw evaluation episodes, summary, inference checkpoints and policy heatmaps. The archived development runs were repeated at the frozen revision and reproduced the original development outputs byte for byte for every setting, including the trained weights and the validation results. Rebuild the comparison using the formal runs.

```sh
mkdir -p results
study_dir=$(mktemp -d results/dqn-replay-XXXXXXXX)
python -m zipfile -e experiments/dqn/runs.zip "$study_dir"
python compare_runs.py --out "$study_dir/summary" --paired-reference q_learning "$study_dir"/final/run-*
python plot_comparison.py "$study_dir/summary" --out "$study_dir/summary/comparison.png"
```

To repeat training, use the repository's experiment runner. The study ran with Python 3.11.2 and NumPy 2.4.6 on an Intel Mac, with one BLAS thread per process. Each manifest records the package versions and source hashes. The following commands reproduce the validation and formal budgets.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p results
study_dir=$(mktemp -d results/dqn-training-XXXXXXXX)
for rate in 0.0005 0.001; do
    for seed in 11001 12001; do
        python run_experiment.py --methods dqn --dqn-learning-rate "$rate" --seed "$seed" \
            --episodes 500 --eval-episodes 200 --eval-seed-start 3100000 --out "$study_dir/development"
    done
done
for seed in 101 201 301 401 501 601 701 801; do
    python run_experiment.py --methods q_learning dqn --dqn-learning-rate 0.001 --seed "$seed" \
        --episodes 5000 --eval-episodes 1000 --eval-seed-start 4000000 --out "$study_dir/final"
done
python compare_runs.py --out "$study_dir/summary" --paired-reference q_learning "$study_dir"/final/run-*
python plot_comparison.py "$study_dir/summary" --out "$study_dir/summary/comparison.png"
```

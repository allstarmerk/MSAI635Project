# Deep Q-learning versus fixed-spread market making

## Protocol

The primary comparison is DQN against fixed-spread in the default synthetic market. Tabular Q-learning provides a same-budget reference. All policies use the same nine quote pairs, step timing, inventory cap, liquidation fee and inventory penalty (`zeta=0.1`). The tabular agent uses 10 elapsed-time bins. DQN receives normalized inventory and the exact fraction of time remaining. The comparison therefore includes both the function approximator and its treatment of time.

Select between DQN learning rates 0.0005 and 0.001 using two development training seeds (11001 and 12001), 500 episodes per fit, and 200 shared validation seeds from 3,100,000 through 3,100,199. Select the rate with the higher mean validation penalized return, weighting each fitted policy equally. Use 0.0005 in the event of an exact tie. The formal experiment uses a separate panel starting at seed 4,000,000. The development panel, selection rule and formal evaluation panel were chosen before running the candidate policies.

Report mean liquidated PnL, post-trade RMS inventory, accepted fills divided by incoming orders, and an episode-level Sharpe-like ratio. The latter is each policy's mean liquidated PnL divided by its sample standard deviation across the held-out markets. Average the policy-specific ratios across training seeds. Report the fixed-spread policy once.

## Development and final configuration

Mean validation penalized return was 2.402582 at learning rate 0.0005 and 2.410170 at 0.001. The two developer training seeds favored different rates individually. The selection rule chose **0.001** for the formal run. [Development results](development.csv)

The final design uses training market seeds 101, 201, 301, 401, 501, 601, 701 and 801, with agent seeds one greater in each case. Train Q-learning and DQN for 5,000 episodes per seed, one million environment steps per policy. Evaluate the saved checkpoints and the two-tick baseline on market seeds 4,000,000 through 4,000,999 inclusive. All fitted policies enter the comparison. Report per-seed estimates and pointwise 95% intervals for per-episode metric differences using the same crossed training-seed/market-seed bootstrap as the tabular experiment.

DQN uses a NumPy network with two 32-unit ReLU layers, nine action values, and an undiscounted objective. A 20,000-transition replay buffer supplies uniform minibatches of 64. Updates begin at 128 transitions, recur every 16 environment steps, and optimize Huber loss using Adam. The frozen target network is copied from the online network every 250 gradient updates. Both learners anneal epsilon from 1.0 to 0.05 across the first half of training, then keep it fixed. For evaluation, both use the first action with the largest estimated value.

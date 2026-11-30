# Training curves from the full study

`learning_curves.png` averages the training curves of the eight full-length runs
(training seeds 101 to 801, 5,000 episodes each, zeta = 0.1). Each line is the
mean over the eight seeds of the 100-episode rolling mean of the penalized
return; the shaded band spans the lowest to highest seed. Returns during
training include exploration, so they sit slightly below the held-out results.

Reproduce it after the full study in the main README:

```sh
python plot_learning_curves.py results/full/run-* --out experiments/learning_curves
```

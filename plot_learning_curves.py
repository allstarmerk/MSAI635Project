"""Average the training curves of several run_experiment.py runs into one chart.

Example:
    python plot_learning_curves.py results/full/run-* --out experiments/learning_curves
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders written by run_experiment.py")
    parser.add_argument("--out", type=Path, required=True, help="folder for learning_curves.png")
    parser.add_argument("--zeta", default="0.1", help="inventory penalty setting to plot (default 0.1)")
    parser.add_argument("--window", type=int, default=100, help="rolling-mean window in episodes (default 100)")
    args = parser.parse_args()

    curves = []
    for run in args.runs:
        path = run / f"zeta-{args.zeta}" / "training_returns.csv"
        if not path.is_file():
            parser.error(f"missing {path}")
        returns = pd.read_csv(path)
        returns["run"] = run.name
        curves.append(returns)
    data = pd.concat(curves, ignore_index=True)
    data["smoothed"] = (data.groupby(["run", "method"], sort=False)["penalized_return"]
                        .transform(lambda s: s.rolling(args.window).mean()))
    mean = (data.dropna(subset=["smoothed"])
            .groupby(["method", "episode"], sort=False)["smoothed"]
            .agg(["mean", "min", "max"]).reset_index())

    n_runs = data["run"].nunique()
    n_episodes = int(data["episode"].max())
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, group in mean.groupby("method", sort=False):
        line, = ax.plot(group["episode"], group["mean"], label=method)
        ax.fill_between(group["episode"], group["min"], group["max"], color=line.get_color(), alpha=0.15)
    ax.set(xlabel="training episode", ylabel=f"penalized return ({args.window}-episode mean)",
           title=f"Training curves, mean of {n_runs} training seeds (band = min to max), zeta={args.zeta}")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.legend()
    fig.tight_layout()

    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "learning_curves.png", dpi=120)
    plt.close(fig)
    print(f"Averaged {n_runs} runs of {n_episodes} episodes; saved to {args.out}")


if __name__ == "__main__":
    main()

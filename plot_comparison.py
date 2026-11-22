"""Plot held-out PnL and inventory exposure from an experiment summary."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_comparison(summary_dir: Path, output: Path) -> None:
    per_seed = pd.read_csv(summary_dir / "per_training_seed.csv")
    means = pd.read_csv(summary_dir / "strategy_means.csv").set_index("strategy")
    if not means.index.is_unique:
        raise ValueError("Expected one mean per strategy")
    styles = {
        "q_learning": ("Q-learning", "#2166A0", "o"),
        "sarsa": ("SARSA", "#AE4823", "^"),
        "dqn": ("DQN", "#08775D", "D"),
    }
    methods = [name for name in means.index if name != "fixed_spread"]
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * 0.18
    metrics = {"pnl": "Liquidated PnL (cash units)", "rms_inventory": "RMS inventory (units)"}
    trained = per_seed[per_seed["strategy"].isin(methods)]
    by_seed = trained.pivot(index="training_market_seed", columns="strategy", values=list(metrics))
    if by_seed.empty or not np.isfinite(by_seed.to_numpy()).all():
        raise ValueError("Expected one finite PnL and RMS inventory for each method and training seed")

    seeds = by_seed.index.astype(int)
    x = np.arange(len(seeds))
    mean_x = len(seeds)
    width = max(8.5, 0.77 * len(seeds) + 5.0)
    fig, axes = plt.subplots(1, 2, figsize=(width, 3.7), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.23, top=0.76, wspace=0.36)

    for ax, (metric, label) in zip(axes, metrics.items()):
        ax.axvspan(mean_x - 0.48, mean_x + 0.48, color="#EFF2F5", zorder=0)
        for method, offset in zip(methods, offsets):
            name, color, marker = styles[method]
            ax.scatter(x + offset, by_seed[metric, method], label=name, marker=marker,
                       s=42, color=color, zorder=3)
            ax.scatter(mean_x + offset, means.loc[method, metric], marker=marker,
                       s=65, color=color, zorder=3)
        ax.axhline(means.loc["fixed_spread", metric], color="#494E56", linestyle="--",
                   linewidth=1.5, label="Fixed spread", zorder=2)
        ax.set_xlim(-0.45, mean_x + 0.5)
        ax.margins(y=0.14)
        ax.set_xticks([*x, mean_x], [*seeds, "Mean"])
        ax.set_ylabel(label)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", color="#DCE1E6", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)

    n_eval = int(means.loc["fixed_spread", "n_eval_seeds"])
    zeta = means.loc["fixed_spread", "zeta"]
    fig.text(0.09, 0.94, "Held-out market-making performance", fontsize=15, weight="bold")
    fig.text(0.09, 0.86, f"{n_eval:,} evaluation episodes per policy   ·   ζ = {zeta:g}",
             fontsize=10, color="#474F59")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=len(methods) + 1, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.supxlabel("Training market seed", y=0.10, fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_dir", type=Path, help="directory containing the summary CSV files")
    parser.add_argument("--out", type=Path, required=True, help="output figure path (e.g. comparison.png)")
    args = parser.parse_args()
    plot_comparison(args.summary_dir, args.out)

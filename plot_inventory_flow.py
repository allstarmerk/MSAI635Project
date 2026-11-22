"""Plot realized inventory flow and the number of decisions behind each rate."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_inventory_flow(flow, output):
    series = [
        ("dqn", "DQN", "#02796F", "o", 0.20),
        ("q_learning", "Q-learning", "#AF4F0F", "s", 0),
        ("fixed_spread", "Fixed-spread", "#415771", "^", -0.20),
    ]
    bounds = sorted(set(zip(flow["q_min"], flow["q_max"])))
    y = np.arange(len(bounds))

    def signed(q):
        return f"{q:+d}".replace("-", "−") if q else "0"

    labels = [signed(lo) if lo == hi else f"{signed(lo)} to {signed(hi)}" for lo, hi in bounds]
    fig, (ax, counts) = plt.subplots(1, 2, figsize=(10.6, 6.3), sharey=True,
                                     gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.13, right=0.98, top=0.79, bottom=0.19, wspace=0.15)
    for i, (method, name, color, marker, offset) in enumerate(series):
        group = flow.loc[flow["strategy"] == method].set_index(["q_min", "q_max"]).loc[bounds]
        ax.scatter(group["net_buy_per_100_steps"], y + offset, s=45, c=color, marker=marker,
                   edgecolors="white", linewidths=0.45, label=name, zorder=3)
        counts.text(i, 1.025, name, color=color, weight="bold", ha="center",
                    transform=counts.get_xaxis_transform(), fontsize=10)
        for row, steps in enumerate(group["steps"]):
            counts.text(i, row, f"{steps:,}", ha="center", va="center", fontsize=10,
                        color="#354151" if steps else "#727982")

    for axis in (ax, counts):
        for edge in y[:-1] + 0.5:
            axis.axhline(edge, color="#E8EBEE", lw=0.8, zorder=0)
        axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
        axis.tick_params(length=0)
    counts.set_xlim(-0.53, 2.53)
    counts.set_xticks([])
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.52, y[-1] + 0.52)
    ax.set_ylabel("Inventory before quoting (units)", labelpad=12)
    max_rate = flow["net_buy_per_100_steps"].abs().max()
    extent = max(10, 10 * np.ceil(max_rate / 10))
    ax.set_xlim(-1.07 * extent, 1.07 * extent)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, symmetric=True))
    ax.axvline(0, color="#606872", lw=1.15)
    ax.grid(axis="x", color="#D5DADF", linestyle=":", linewidth=0.7)
    ax.set_xlabel("Net units per 100 decisions  (− sell, + buy)", labelpad=9)
    counts.set_title("Decisions observed", y=1.08, fontsize=11, weight="bold")
    fig.suptitle("Realized buying and selling by inventory", x=0.035, y=0.97,
                 ha="left", fontsize=17, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), ncol=3, frameon=False,
              handletextpad=0.2, borderaxespad=0, columnspacing=0.8, fontsize=9.5)
    fig.text(0.035, 0.058, "All 1,000 held-out markets per policy. Learned strategies pool eight checkpoints each. "
             "The fixed policy runs once per market.", fontsize=9)
    fig.text(0.035, 0.030, "Each decision counts, including zero fills. At the hard limits (±20), "
             "the simulator blocks fills that increase exposure.", fontsize=9)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)

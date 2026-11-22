"""Summarize greedy bid/ask quotes from the eight final Q-learning and DQN runs."""
import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_making.agents import TabularAgent
from market_making.dqn import DQNAgent


POLICIES = {"q_learning": TabularAgent, "dqn": DQNAgent}
LABELS = {"q_learning": "Tabular Q-learning", "dqn": "DQN"}


def policy_grid(agent):
    """Return joint quotes and training coverage by inventory and elapsed step."""
    q_max, T = agent.q_max, agent.T
    quotes = np.array([[agent.act(q, q_max, t, T) for t in range(T)]
                       for q in range(-q_max, q_max + 1)], dtype=np.int8)
    if isinstance(agent, TabularAgent):
        time_bins = [agent.state_index(0, t)[1] for t in range(T)]
        covered = (agent.visits.sum(axis=2) > 0)[:, time_bins]
    else:
        covered = agent.state_visits > 0
    # All episodes open flat. A later visit in the first tabular bin cannot change this.
    covered[:q_max, 0] = False
    covered[q_max + 1:, 0] = False
    return quotes, covered


def read_final_policies(archive: Path):
    by_seed = {}
    market = None
    with ZipFile(archive) as bundle:
        for name in bundle.namelist():
            path = PurePosixPath(name)
            if len(path.parts) != 3 or path.parts[0] != "final" or path.name != "manifest.json":
                continue
            manifest = json.loads(bundle.read(name))
            seed = manifest["training_market_seed"]
            if seed in by_seed or set(manifest["methods"]) != set(POLICIES) or len(manifest["settings"]) != 1:
                raise ValueError(f"{name}: expected a unique training seed and both methods in one setting")
            setting = manifest["settings"][0]
            if market is None:
                market = setting["market"]
            elif market != setting["market"]:
                raise ValueError(f"{name}: market configuration differs between final runs")
            by_seed[seed] = {}
            for method, cls in POLICIES.items():
                filename = path.parent / setting["directory"] / setting["agents"][method]["checkpoint"]
                agent = cls.load(BytesIO(bundle.read(str(filename))))
                if (agent.method, agent.q_max, agent.T) != (method, market["q_max"], market["T"]):
                    raise ValueError(f"{filename}: checkpoint disagrees with the manifest")
                by_seed[seed][method] = policy_grid(agent)

    seeds = sorted(by_seed)
    if seeds != list(range(101, 802, 100)):
        raise ValueError("expected all eight matched formal training seeds, 101 through 801 in steps of 100")
    quotes = {method: np.stack([by_seed[s][method][0] for s in seeds]) for method in POLICIES}
    support = {method: np.stack([by_seed[s][method][1] for s in seeds]) for method in POLICIES}
    return quotes, support, seeds, market["q_max"], market["T"]


def midpoint_quotes(quotes, support, seeds, q_max, T):
    """Count actual joint quotes. Keep every mode when several pairs tie."""
    t = T // 2
    if q_max < 10:
        raise ValueError("the midpoint inventory probes require an inventory limit of at least 10")
    rows = []
    for method, grid in quotes.items():
        for q in (-10, 0, 10):
            voting_seeds = {}
            for seed, pair in zip(seeds, grid[:, q_max + q, t], strict=True):
                voting_seeds.setdefault(tuple(pair), []).append(seed)
            largest_count = max(map(len, voting_seeds.values()))
            for (bid, ask), voters in sorted(voting_seeds.items(), key=lambda item: (-len(item[1]), item[0])):
                rows.append({
                    "strategy": method, "elapsed_step": t, "remaining_steps": T - t, "inventory": q,
                    "d_bid": bid, "d_ask": ask, "model_count": len(voters), "is_mode": len(voters) == largest_count,
                    "training_market_seeds": ",".join(map(str, voters)), "n_models": len(seeds),
                    "n_supported_models": int(support[method][:, q_max + q, t].sum()),
                })
    return pd.DataFrame(rows)


def direction_summary(quotes, support, q_max):
    """Equal-weight model/state counts on common supported cells with nonzero inventory."""
    inventory_sign = np.sign(np.arange(-q_max, q_max + 1))[:, None]
    common = np.logical_and.reduce([covered.all(axis=0) for covered in support.values()])
    common &= inventory_sign != 0
    rows = []
    for method, grid in quotes.items():
        signed_skew = inventory_sign * (grid[..., 0] - grid[..., 1])
        values = signed_skew[:, common]
        rows.append({
            "strategy": method, "common_nonzero_cells": int(common.sum()), "n_models": len(grid),
            "positive": int((values > 0).sum()), "zero": int((values == 0).sum()),
            "negative": int((values < 0).sum()), "total": values.size,
        })
    return pd.DataFrame(rows)


def plot_heatmaps(quotes, support, q_max, T, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.85, bottom=0.19, top=0.82, hspace=0.35, wspace=0.12)
    colors = plt.get_cmap("viridis").with_extremes(bad="#D6D9DC")
    extent = [T + 0.5, 0.5, -q_max - 0.5, q_max + 0.5]
    for row, method in enumerate(POLICIES):
        supported = support[method].all(axis=0)
        for side, side_label in enumerate(("Bid", "Ask")):
            ax = axes[row, side]
            distances = quotes[method][..., side]
            means = np.ma.masked_where(~supported, distances.mean(axis=0))
            image = ax.imshow(means, cmap=colors, origin="lower", extent=extent, interpolation="nearest",
                              aspect="auto", vmin=1, vmax=3)
            consensus = np.maximum.reduce([(distances == d).sum(axis=0) for d in (1, 2, 3)])
            if supported.any():
                agree = (consensus[supported] >= 6).mean()
                agreement = f"≥6/8 agree in {agree:.1%} of colored cells"
            else:
                agreement = "No cells covered by all eight models"
            ax.set_title(f"{LABELS[method]}  ·  {side_label}", loc="left", fontsize=11, weight="bold", pad=19)
            ax.text(0, 1.025, agreement, transform=ax.transAxes, fontsize=9, color="#45515B")
            ax.set_xticks([T, 3*T//4, T//2, T//4, 1])
            ax.set_yticks([-q_max, -q_max//2, 0, q_max//2, q_max])
        axes[row, 0].set_ylabel("Inventory before quoting (units)")

    cax = fig.add_axes([0.877, 0.31, 0.017, 0.39])
    bar = fig.colorbar(image, cax=cax, ticks=[1, 1.5, 2, 2.5, 3])
    bar.set_label("Mean quote distance (ticks)", labelpad=8)
    fig.text(0.09, 0.952, "How inventory and time affect quoted distances", fontsize=16, weight="bold")
    fig.text(0.09, 0.904, "Each policy quotes 1, 2 or 3 ticks per side. Color averages eight trained policies.",
             fontsize=10.5, color="#37434D")
    fig.text(0.47, 0.122, "Steps remaining in the episode", ha="center", fontsize=11)
    fig.text(0.09, 0.052, "Gray cells lack training coverage in at least one model or are unreachable at episode start.",
             fontsize=9.5, color="#37434D")
    fig.text(0.09, 0.027, "Coverage uses inventory and elapsed-time bin for Q-learning, and inventory and exact step for DQN.",
             fontsize=9.5, color="#37434D")
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="DQN study ZIP with final run checkpoints")
    parser.add_argument("--out", required=True, type=Path, help="output directory for two CSV files and the figure")
    args = parser.parse_args()
    quotes, support, seeds, q_max, T = read_final_policies(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    midpoint_quotes(quotes, support, seeds, q_max, T).to_csv(args.out / "midpoint_quotes.csv", index=False)
    direction_summary(quotes, support, q_max).to_csv(args.out / "direction_summary.csv", index=False)
    plot_heatmaps(quotes, support, q_max, T, args.out / "quote_heatmaps.png")
    print(f"Saved policy summaries for {len(seeds)} matched training seeds to {args.out.resolve()}")


if __name__ == "__main__":
    main()

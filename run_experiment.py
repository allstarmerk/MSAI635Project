"""Train market-making agents and evaluate their saved policies against fixed quotes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_making.agents import METHODS, TabularAgent
from market_making.baselines import FixedSpreadBaseline
from market_making.dqn import DQNAgent
from market_making.env import ACTIONS
from market_making.evaluation import evaluate_policy, summarize
from market_making.simulator import MarketSimulator, SimulatorParams

DEFAULT_EVAL_SEED = 1_000_000


def plot_policy(agent: TabularAgent | DQNAgent, path: Path, title: str) -> None:
    if isinstance(agent, DQNAgent):
        q, t = np.meshgrid(np.arange(-agent.q_max, agent.q_max + 1), np.arange(agent.T), indexing="ij")
        states = np.column_stack((q.ravel() / agent.q_max, (agent.T - t.ravel()) / agent.T))
        greedy = agent.q_values(states).argmax(axis=-1).reshape(q.shape)
        visited = agent.state_visits > 0
    else:
        greedy = agent.Q.argmax(axis=2)
        visited = agent.visits.sum(axis=2) > 0
    d_bid = np.where(visited, np.array([a[0] for a in ACTIONS])[greedy], np.nan)
    d_ask = np.where(visited, np.array([a[1] for a in ACTIONS])[greedy], np.nan)
    panels = [("d_bid (ticks)", d_bid, "viridis"), ("d_ask (ticks)", d_ask, "viridis"),
              ("skew = d_bid - d_ask", d_bid - d_ask, "coolwarm")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    extent = [0, agent.T, -agent.q_max - 0.5, agent.q_max + 0.5]
    for ax, (name, data, cmap) in zip(axes, panels):
        lim = (-2, 2) if "skew" in name else (1, 3)
        im = ax.imshow(data, aspect="auto", origin="lower", extent=extent, interpolation="nearest",
                       cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_title(name)
        ax.set_xlabel("time step t")
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel("inventory q")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def source_info() -> dict:
    root = Path(__file__).resolve().parent
    files = [Path(__file__).resolve(), *sorted((root / "market_making").glob("*.py"))]
    # File hashes identify the code used even when a worktree has uncommitted edits.
    hashes = {str(f.relative_to(root)): sha256(f.read_bytes()).hexdigest() for f in files}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        head = None
    return {"git_commit": head, "sha256": hashes}


def run_setting(directory: Path, params: SimulatorParams, args, eval_seeds: range) -> dict:
    directory.mkdir()
    training = []
    agents = {}
    evaluations = {"fixed_spread": evaluate_policy(FixedSpreadBaseline(2), params, eval_seeds)}
    for method in args.methods:
        if method == "dqn":
            agent = DQNAgent(params.q_max, params.T, seed=args.seed + 1, learning_rate=args.dqn_learning_rate)
            config = agent.config
        else:
            agent = TabularAgent(method, params.q_max, params.T, n_time_bins=args.time_bins,
                                 seed=args.seed + 1)
            config = {
                "gamma": agent.gamma, "lr_min": agent.lr_min, "lr_power": agent.lr_power,
                "eps_start": agent.eps_start, "eps_end": agent.eps_end, "eps_decay_frac": agent.eps_decay_frac,
            }
        start = perf_counter()
        returns = agent.train(MarketSimulator(params, seed=args.seed), args.episodes)
        print(f"zeta={params.zeta:g}  {method:<10} trained {args.episodes} episodes in {perf_counter() - start:.1f}s",
              flush=True)
        training.append(pd.DataFrame({"method": method, "episode": range(1, args.episodes + 1),
                                      "penalized_return": returns}))
        checkpoint = directory / f"{method}.npz"
        agent.save(checkpoint)
        agents[method] = {"checkpoint": checkpoint.name, **config}
        policy = type(agent).load(checkpoint)
        evaluations[method] = evaluate_policy(policy, params, eval_seeds)
        plot_policy(policy, directory / f"{method}.png", f"{method} (zeta={params.zeta})")

    pd.concat(training, ignore_index=True).to_csv(directory / "training_returns.csv", index=False)
    pd.concat(evaluations, names=["strategy", "eval_seed"]).to_csv(directory / "episodes.csv")
    summarize(evaluations).to_csv(directory / "summary.csv", index_label="strategy")
    return {"directory": directory.name, "market": asdict(params), "agents": agents}


def write_reports(staging: Path, settings: list[dict], args) -> dict[str, Path]:
    """Build the team's sweep reports from the same tables used for checkpoint evaluation."""
    exports = {name: Path(name) for name in
               ("summary.csv", "episodes.csv", "learning_curves.png", "tradeoff.png")}
    summaries, episodes = [], []
    curve_fig, curve_ax = plt.subplots(figsize=(8, 4.5))
    window = max(1, args.episodes // 100)
    for setting in settings:
        folder = Path(setting["directory"])
        zeta = setting["market"]["zeta"]
        label = f"{zeta:g}"
        # Keep the original compact filenames unless rounding would alias two coefficients.
        if sum(f"{z:g}" == label for z in args.zeta) > 1:
            label = str(zeta)
        for method, agent in setting["agents"].items():
            checkpoint = f"dqn_zeta{label}.npz" if method == "dqn" else f"qtable_{method}_zeta{label}.npz"
            exports[checkpoint] = folder / agent["checkpoint"]
            exports[f"policy_{method}_zeta{label}.png"] = folder / f"{method}.png"

        for table, rows in (("summary", summaries), ("episodes", episodes)):
            # Carry the recorded decimal strings into the combined export unchanged.
            frame = pd.read_csv(staging / folder / f"{table}.csv", dtype=str)
            frame["strategy"] = frame["strategy"].replace({"fixed_spread": "fixed_spread_2"})
            frame.insert(1, "zeta", zeta)
            rows.append(frame)
        print(f"\nzeta={zeta:g}  ({args.eval_episodes} held-out episodes)")
        columns = ["strategy", "pnl", "pnl_se", "rms_inventory", "fill_ratio", "terminal_inv",
                   "penalized_return", "pnl_sharpe"]
        display = summaries[-1][columns].set_index("strategy").astype(float)
        print(display.round(3).to_string())

        returns = pd.read_csv(staging / folder / "training_returns.csv")
        for method, group in returns.groupby("method", sort=False):
            smooth = group["penalized_return"].rolling(window).mean()
            curve_ax.plot(group["episode"], smooth, label=f"{method}, zeta={label}")

    curve_ax.set(xlabel="training episode", ylabel=f"penalized return ({window}-episode mean)",
                 title="Training curves (includes exploration)")
    curve_ax.legend()
    curve_fig.tight_layout()
    curve_fig.savefig(staging / "learning_curves.png", dpi=120)
    plt.close(curve_fig)

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(staging / "summary.csv", index=False)
    pd.concat(episodes, ignore_index=True).to_csv(staging / "episodes.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_data = summary.astype({"rms_inventory": float, "pnl": float, "pnl_se": float})
    for method, group in plot_data.groupby("strategy", sort=False):
        errors = group["pnl_se"]
        ax.errorbar(group["rms_inventory"], group["pnl"], yerr=errors if errors.notna().any() else None,
                    marker="o", label=method)
        if len(settings) > 1 and method != "fixed_spread_2":
            for row in group.itertuples():
                ax.annotate(f"ζ={row.zeta:g}", (row.rms_inventory, row.pnl),
                            textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set(xlabel="RMS inventory (lower = less risk)", ylabel="mean episode PnL",
           title="Profitability vs inventory risk")
    ax.legend()
    fig.tight_layout()
    fig.savefig(staging / "tradeoff.png", dpi=120)
    plt.close(fig)
    return exports


def publish_flat_files(run: Path, exports: dict[str, Path]) -> None:
    """Refresh the original flat output paths without modifying a completed run."""
    out = run.parent
    with TemporaryDirectory(dir=out, prefix=".export-") as temporary:
        staged = Path(temporary)
        for name, source in exports.items():
            shutil.copyfile(run / source, staged / name)

        # Concurrent training runs keep independent bundles. Serialize only the flat export.
        with (out / ".export.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            for name in exports:
                if (out / name).is_dir():
                    raise IsADirectoryError(out / name)
            for name in exports:
                (staged / name).replace(out / name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=30_000, help="training episodes per agent")
    ap.add_argument("--eval-episodes", type=int, default=1_000, help="held-out evaluation episodes")
    ap.add_argument("--zeta", type=float, nargs="+", default=[0.1], help="inventory-penalty coefficient(s)")
    ap.add_argument("--time-bins", type=int, default=10)
    ap.add_argument("--methods", nargs="+", choices=(*METHODS, "dqn"), default=METHODS,
                    help="agents to train; the fixed-spread baseline is always evaluated")
    ap.add_argument("--dqn-learning-rate", type=float, default=0.0005)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-seed-start", type=int, default=DEFAULT_EVAL_SEED,
                    help="first held-out market seed, shared across training runs (default: 1000000)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="parent directory for completed runs")
    args = ap.parse_args()
    if len(set(args.methods)) != len(args.methods):
        ap.error("each selected method must be unique")
    if not np.isfinite(args.dqn_learning_rate) or args.dqn_learning_rate <= 0:
        ap.error("the DQN learning rate must be finite and positive")
    if min(args.episodes, args.eval_episodes, args.time_bins) < 1 or args.seed < 0:
        ap.error("episode counts and time bins must be positive, and the seed must be nonnegative")
    if any(not np.isfinite(z) or z < 0 for z in args.zeta) or len(set(args.zeta)) != len(args.zeta):
        ap.error("zeta values must be finite, nonnegative and distinct")

    if args.eval_seed_start < 0:
        ap.error("the first held-out market seed must be nonnegative")
    eval_seeds = range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes)
    if args.seed in eval_seeds or args.seed + 1 in eval_seeds:
        ap.error("held-out seeds must exclude the training market and agent seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out, prefix=".run-") as temporary:
        staging = Path(temporary)
        settings = [run_setting(staging / f"zeta-{z}", SimulatorParams(zeta=z), args, eval_seeds)
                    for z in args.zeta]
        exports = write_reports(staging, settings, args)
        manifest = {
            "source": source_info(),
            "python": platform.python_version(),
            "dependencies": {p: version(p) for p in ("numpy", "gymnasium", "pandas", "matplotlib")},
            "methods": list(args.methods), "training_episodes_per_method": args.episodes,
            "evaluation_episodes_per_strategy": args.eval_episodes, "time_bins": args.time_bins,
            "training_market_seed": args.seed, "training_agent_seed": args.seed + 1,
            "eval_seed_start": eval_seeds.start, "eval_seed_stop_exclusive": eval_seeds.stop,
            "evaluation_ties": "first maximum in ACTIONS order", "fixed_spread_distance_ticks": 2,
            "settings": settings,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Publish the complete bundle together. Repeats keep earlier runs available for comparison.
        destination = staging.with_name(staging.name.removeprefix("."))
        staging.rename(destination)
    print(f"Saved {len(settings)} setting(s) to {destination.resolve()}")
    publish_flat_files(destination, exports)


if __name__ == "__main__":
    main()

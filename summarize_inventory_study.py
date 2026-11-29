"""Summarize the held-out, paired policy evaluations in the inventory study.

Each strategy mean weights its checkpoints equally. Differences are paired by
market and, for two learners, by training seed. Intervals are pointwise 95%
percentile intervals. Deterministic policy pairs resample only market seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_inventory_flow import TRAIN_SEEDS
from run_inventory_study import LEARNERS, TEST_SEEDS
from compare_runs import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, METRICS, summarize_contrast


BASELINES = ("fixed_spread", "inventory_threshold")
KEYS = ["regime", "train_zeta", "strategy", "training_seed", "eval_seed"]


def read_panel(path: Path, training_seeds=TRAIN_SEEDS, eval_seeds=TEST_SEEDS):
    """Align complete policy-by-market arrays to the specified seed axes."""
    frame = pd.read_csv(path, usecols=KEYS + list(METRICS),
                        dtype={"training_seed": "Int64", "eval_seed": "Int64"})
    if frame.empty or frame.drop(columns=["training_seed", "fill_ratio"]).isna().any().any():
        raise ValueError("empty evaluation or missing labels or metrics")
    if not frame.regime.eq("symmetric").all() or not frame.train_zeta.eq(0.1).all():
        raise ValueError("expected the symmetric market and training penalty 0.1")
    if np.isinf(frame[list(METRICS)].to_numpy()).any():
        raise ValueError("infinite episode metric")
    if frame.duplicated(KEYS).any():
        raise ValueError("duplicate policy-market evaluation")
    if set(frame.strategy) != set(BASELINES + LEARNERS):
        raise ValueError("expected both baselines and all three learners")
    if not frame.training_seed.isna().equals(frame.strategy.isin(BASELINES)):
        raise ValueError("only deterministic baselines must have a blank training seed")
    if not frame.training_seed.dropna().isin(training_seeds).all() or not frame.eval_seed.isin(eval_seeds).all():
        raise ValueError("unexpected training or held-out market seed")

    panel = {}
    for method, records in frame.groupby("strategy"):
        n_policies = 1 if method in BASELINES else len(training_seeds)
        # Exact membership and uniqueness above mean this size covers the full grid.
        if len(records) != n_policies * len(eval_seeds):
            raise ValueError(f"{method}: incomplete training or market seed panel")
        ordered = records.sort_values(["training_seed", "eval_seed"])
        panel[method] = ordered[list(METRICS)].to_numpy(dtype=float).reshape(n_policies, len(eval_seeds), -1)

    # When a fill ratio is undefined, compare all policies on the same remaining markets.
    j = METRICS.index("fill_ratio")
    valid = np.isfinite(np.concatenate([a[:, :, j] for a in panel.values()])).all(axis=0)
    for array in panel.values():
        array[:, ~valid, j] = np.nan
    return panel


def summarize_deterministic(delta: np.ndarray):
    """Paired difference between two fixed policies, with one stochastic axis."""
    market_delta = delta[0]
    n = len(market_delta)
    mean = market_delta.mean() if n else np.nan
    low, high = np.nan, np.nan
    if n >= 2:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        bootstrap = np.empty(BOOTSTRAP_DRAWS)
        for start in range(0, BOOTSTRAP_DRAWS, 100):
            batch = bootstrap[start:start + 100]
            samples = rng.integers(n, size=(len(batch), n))
            batch[:] = market_delta[samples].mean(axis=1)
        low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {"n_training_seeds": 0, "n_eval_seeds": n, "mean_delta": mean,
            "training_sd": np.nan, "market_se": market_delta.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
            "min_training_delta": np.nan, "max_training_delta": np.nan, "ci95_low": low, "ci95_high": high}


def strategy_tables(panel, training_seeds=TRAIN_SEEDS):
    per_seed = []
    for method, array in panel.items():
        for i, seed in enumerate([None] if method in BASELINES else sorted(training_seeds)):
            values = array[i]
            row = {"regime": "symmetric", "train_zeta": 0.1, "strategy": method, "training_seed": seed,
                   "n_eval_seeds": len(values),
                   "n_fill_ratio_seeds": np.isfinite(values[:, METRICS.index("fill_ratio")]).sum()}
            for j, metric in enumerate(METRICS):
                finite = values[:, j][np.isfinite(values[:, j])]
                row[metric] = finite.mean() if len(finite) else np.nan
            pnl = values[:, METRICS.index("pnl")]
            sd = pnl.std(ddof=1) if len(pnl) > 1 else np.nan
            row["pnl_std"] = sd
            row["pnl_sharpe"] = row["pnl"] / sd if sd > 0 and np.ptp(pnl) > 0 else np.nan
            per_seed.append(row)
    seeds = pd.DataFrame(per_seed).astype({"training_seed": "Int64"})
    by_strategy = seeds.groupby(["regime", "train_zeta", "strategy"])
    means = by_strategy[[*METRICS, "pnl_std", "pnl_sharpe"]].mean()
    means["n_policies"] = by_strategy.size()
    means["n_pnl_sharpe_policies"] = by_strategy.pnl_sharpe.count()
    means[["n_eval_seeds", "n_fill_ratio_seeds"]] = by_strategy[["n_eval_seeds", "n_fill_ratio_seeds"]].first()
    return seeds, means.reset_index()


def paired_differences(panel):
    pairs = [("inventory_threshold", "fixed_spread")]
    pairs.extend((method, baseline) for method in LEARNERS for baseline in BASELINES)
    pairs.append(("sarsa", "dqn"))
    records = []
    for method, reference in pairs:
        for j, metric in enumerate(METRICS):
            delta = panel[method][:, :, j] - panel[reference][:, :, j]
            delta = delta[:, np.isfinite(delta).all(axis=0)]
            if method in BASELINES and reference in BASELINES:
                result = summarize_deterministic(delta)
            else:
                result = summarize_contrast(delta)
            records.append({"comparison": "strategy", "regime": "symmetric", "train_zeta": 0.1,
                            "strategy": method, "reference_regime": "symmetric", "reference_train_zeta": 0.1,
                            "reference_strategy": reference, "metric": metric, **result})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="held-out episodes CSV, optionally gzipped")
    parser.add_argument("--out", type=Path, required=True, help="directory for the three comparison tables")
    args = parser.parse_args()
    panel = read_panel(args.episodes)
    seeds, means = strategy_tables(panel)
    contrasts = paired_differences(panel)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds.to_csv(args.out / "per_training_seed.csv", index=False)
    means.to_csv(args.out / "strategy_means.csv", index=False)
    contrasts.to_csv(args.out / "contrasts.csv", index=False)
    print(f"Saved {len(means)} strategy means and {len(contrasts)} paired contrasts to {args.out}")


if __name__ == "__main__":
    main()

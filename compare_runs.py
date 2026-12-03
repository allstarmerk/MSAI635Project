"""Compare independently trained policies on the same held-out market seeds.

Contrasts are learned policy minus fixed_spread, paired by evaluation seed.
An optional learned reference also pairs methods within each training run. The
95% percentile intervals resample training runs and evaluation seeds separately
with replacement (4,000 draws, seed 635). All methods use the same resamples.
For fill ratio, all tables use only markets with a defined value for every policy.
The episode PnL mean/std ratio is calculated across markets for each policy.
Strategy means give equal weight to policies with a defined ratio.
Blank uncertainty estimates indicate fewer than two samples along a required axis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


BASELINE = "fixed_spread"
METRICS = ("pnl", "rms_inventory", "fill_ratio", "terminal_inv", "liquidation_cost", "penalized_return")
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 635


def read_run(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if len(manifest["settings"]) != 1:
        raise ValueError(f"{directory}: expected a run with exactly one zeta setting")
    setting = manifest["settings"][0]
    methods = manifest["methods"]
    if (not methods or BASELINE in methods or len(set(methods)) != len(methods)
            or set(methods) != set(setting["agents"])):
        raise ValueError(f"{directory}: inconsistent methods and agent configurations")
    hashes = manifest["source"]["sha256"]
    if not hashes or not manifest["dependencies"] or not setting["market"]:
        raise ValueError(f"{directory}: missing source hashes, dependencies or market configuration")
    config_keys = ("python", "dependencies", "methods", "training_episodes_per_method", "time_bins",
                   "evaluation_ties", "fixed_spread_distance_ticks", "evaluation_episodes_per_strategy",
                   "eval_seed_start", "eval_seed_stop_exclusive")
    config = {key: manifest[key] for key in config_keys}
    config.update(sha256=hashes, market=setting["market"], agents=setting["agents"])
    seeds = range(manifest["eval_seed_start"], manifest["eval_seed_stop_exclusive"])
    if (not seeds or len(seeds) != config["evaluation_episodes_per_strategy"]
            or seeds.start < 0 or config["training_episodes_per_method"] < 1):
        raise ValueError(f"{directory}: invalid training budget or evaluation seed range")
    training = (manifest["training_market_seed"], manifest["training_agent_seed"])
    if any(type(seed) is not int or seed < 0 or seed in seeds for seed in training) or training[0] == training[1]:
        raise ValueError(f"{directory}: training RNG seeds must be distinct and held out from evaluation")

    path = directory / setting["directory"] / "episodes.csv"
    frame = pd.read_csv(path)
    index = pd.MultiIndex.from_product([[BASELINE, *methods], seeds], names=["strategy", "eval_seed"])
    frame = frame.set_index(index.names)
    if not frame.index.is_unique or len(frame) != len(index) or not index.isin(frame.index).all():
        raise ValueError(f"{path}: expected exactly one row per strategy and evaluation seed")
    frame = frame.loc[index, list(METRICS)].astype(float)
    if np.isinf(frame.to_numpy()).any() or frame.drop(columns="fill_ratio").isna().any().any():
        raise ValueError(f"{path}: metrics must be finite, except undefined fill ratios")
    return config, training, frame


def crossed_interval(delta: np.ndarray) -> tuple[float, float]:
    """Resample whole training rows and matched evaluation columns from a balanced table."""
    n_train, n_market = delta.shape
    if min(n_train, n_market) < 2:
        return np.nan, np.nan
    # Restarting the generator gives each strategy identical row/column resamples.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_means = np.empty(BOOTSTRAP_DRAWS)
    for draw in range(BOOTSTRAP_DRAWS):
        rows = rng.integers(n_train, size=n_train)
        cols = rng.integers(n_market, size=n_market)
        boot_means[draw] = delta[rows].mean(axis=0)[cols].mean()
    return tuple(np.quantile(boot_means, [0.025, 0.975]))


def summarize_contrast(delta: np.ndarray) -> dict:
    """Summarize paired differences, with training runs as rows and markets as columns."""
    n_policies, n_valid = delta.shape
    train_means = delta.mean(axis=1) if n_valid else np.full(n_policies, np.nan)
    low, high = crossed_interval(delta)
    return {
        "n_training_seeds": n_policies, "n_eval_seeds": n_valid, "mean_delta": train_means.mean(),
        "training_sd": train_means.std(ddof=1) if n_policies > 1 else np.nan,
        "market_se": delta.mean(axis=0).std(ddof=1) / np.sqrt(n_valid) if n_valid > 1 else np.nan,
        "min_training_delta": train_means.min(), "max_training_delta": train_means.max(),
        "ci95_low": low, "ci95_high": high,
    }


def compare_runs(run_dirs: list[Path], out: Path, paired_reference: str | None = None) -> None:
    if not run_dirs:
        raise ValueError("provide at least one run directory")
    runs = {}
    training_rngs = set()
    reference = None
    baseline = None
    for directory in run_dirs:
        config, training, frame = read_run(directory)
        if reference is None:
            reference = config
            baseline = frame.loc[BASELINE]
        else:
            mismatches = [name for name in reference if reference[name] != config[name]]
            if mismatches:
                raise ValueError(f"{directory}: incompatible run fields: {', '.join(mismatches)}")
            if not baseline.equals(frame.loc[BASELINE]):
                raise ValueError(f"{directory}: fixed_spread results differ on shared evaluation seeds")
        if training_rngs.intersection(training):
            raise ValueError(f"{directory}: overlapping training RNG seeds {training}")
        training_rngs.update(training)
        runs[training] = frame

    if paired_reference is not None and paired_reference not in reference["methods"]:
        raise ValueError(f"paired reference must be a trained method from these runs: {reference['methods']}")
    training_seeds = sorted(runs)
    # Each array is policy x evaluation seed x metric. A deterministic baseline has one policy.
    values = {BASELINE: baseline.to_numpy()[None, :, :]}
    for method in reference["methods"]:
        values[method] = np.stack([runs[training].loc[method].to_numpy() for training in training_seeds])
    n_market = len(baseline)
    zeta = reference["market"]["zeta"]
    fill_index = METRICS.index("fill_ratio")
    fill_valid = np.ones(n_market, dtype=bool)
    for array in values.values():
        fill_valid &= np.isfinite(array[:, :, fill_index]).all(axis=0)
    if not fill_valid.all():
        warnings.warn(f"fill_ratio uses {fill_valid.sum()}/{n_market} evaluation seeds defined for every policy")

    per_training, strategies, contrasts, learned_contrasts = [], [], [], []
    for strategy, array in values.items():
        n_policies = len(array)
        counts = {"n_eval_seeds": n_market, "n_fill_ratio_seeds": int(fill_valid.sum())}
        summary = {"zeta": zeta, "strategy": strategy, "n_policies": n_policies, **counts}
        seeds = [(None, None)] if strategy == BASELINE else training_seeds
        rows = [{"zeta": zeta, "strategy": strategy, "training_market_seed": market,
                 "training_agent_seed": agent, **counts} for market, agent in seeds]
        for i, metric in enumerate(METRICS):
            keep = fill_valid if metric == "fill_ratio" else slice(None)
            samples = array[:, keep, i]
            n_valid = samples.shape[1]
            policy_means = samples.mean(axis=1) if n_valid else np.full(n_policies, np.nan)
            summary[metric] = policy_means.mean()
            for row, mean in zip(rows, policy_means):
                row[metric] = mean
            if strategy == BASELINE:
                continue
            labels = {"zeta": zeta, "strategy": strategy, "metric": metric}
            contrasts.append({**labels, **summarize_contrast(samples - values[BASELINE][:, keep, i])})
            if paired_reference is not None and strategy != paired_reference:
                difference = samples - values[paired_reference][:, keep, i]
                learned_contrasts.append({**labels, "reference_strategy": paired_reference,
                                          **summarize_contrast(difference)})
        pnl = array[:, :, METRICS.index("pnl")]
        ratios = np.full(n_policies, np.nan)
        if n_market > 1:
            std = pnl.std(axis=1, ddof=1)
            varying_pnl = (std > 0) & (pnl.max(axis=1) > pnl.min(axis=1))
            np.divide(pnl.mean(axis=1), std, out=ratios, where=varying_pnl)
        for row, ratio in zip(rows, ratios):
            row["pnl_sharpe"] = ratio
        valid_ratios = ratios[np.isfinite(ratios)]
        summary["pnl_sharpe"] = valid_ratios.mean() if valid_ratios.size else np.nan
        summary["n_pnl_sharpe_policies"] = valid_ratios.size
        per_training.extend(rows)
        strategies.append(summary)

    out.mkdir(parents=True, exist_ok=True)
    per_seed = pd.DataFrame(per_training).astype({"training_market_seed": "Int64", "training_agent_seed": "Int64"})
    per_seed.to_csv(out / "per_training_seed.csv", index=False)
    pd.DataFrame(strategies).to_csv(out / "strategy_means.csv", index=False)
    baseline_contrasts = pd.DataFrame(contrasts)
    baseline_contrasts.to_csv(out / "contrasts.csv", index=False)
    if paired_reference is not None:
        columns = [*baseline_contrasts.columns, "reference_strategy"]
        pd.DataFrame(learned_contrasts, columns=columns).to_csv(out / "learned_contrasts.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="directory for the comparison tables")
    parser.add_argument("--paired-reference", help="also compare other trained methods against this method")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="completed single-setting run directories")
    args = parser.parse_args()
    try:
        compare_runs(args.run_dirs, args.out, args.paired_reference)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f"Cannot compare runs: {exc}\n")
    print(f"Saved comparison tables to {args.out.resolve()}")


if __name__ == "__main__":
    main()

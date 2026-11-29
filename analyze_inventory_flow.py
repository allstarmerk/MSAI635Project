"""Replay the formal DQN experiment and measure accepted fills by pre-trade inventory."""
import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

from market_making.agents import TabularAgent
from market_making.baselines import FixedSpreadBaseline
from market_making.dqn import DQNAgent
from market_making.simulator import MarketSimulator, SimulatorParams


BANDS = ((-20, -20), (-19, -16), (-15, -6), (-5, -1), (0, 0), (1, 5), (6, 15), (16, 19), (20, 20))
BAND_INDEX = {q: i for i, (low, high) in enumerate(BANDS) for q in range(low, high + 1)}
COUNT_FIELDS = ("steps", "zero_fill_steps", "buy_units", "sell_units")
METRICS = ("pnl", "rms_inventory", "fill_ratio", "terminal_inv", "liquidation_cost", "penalized_return")
METHODS = {"q_learning": TabularAgent, "dqn": DQNAgent}
TRAIN_SEEDS = range(101, 802, 100)
EVAL_SEEDS = range(4_000_000, 4_001_000)


def replay_episode(policy, sim, market_path=None):
    """Count ordinary fills. The terminal liquidation charge is separate from order flow."""
    sim.reset()
    params = sim.params
    initial_q, initial_wealth = sim.q, sim.wealth
    counts = np.zeros((len(BANDS), len(COUNT_FIELDS)), dtype=np.int64)
    inv_sq, orders, total_reward = 0, 0, 0.0
    done = False
    while not done:
        q = sim.q
        quote = policy.act(q, params.q_max, sim.t, params.T)
        _, reward, done, info = sim.step(*quote)
        if market_path is not None:
            market_path[sim.t - 1] = (sim.S, info["n_buy"], info["n_sell"])
        bought, sold = info["f_bid"], info["f_ask"]
        if sim.q - q != bought - sold:
            raise ValueError("accepted fills disagree with the step inventory change")
        band = counts[BAND_INDEX[q]]
        band[0] += 1
        band[1] += bought == 0 and sold == 0
        band[2] += bought
        band[3] += sold
        inv_sq += sim.q**2
        orders += info["n_buy"] + info["n_sell"]
        total_reward += reward

    steps, _, buy_units, sell_units = counts.sum(axis=0)
    if steps != params.T or buy_units - sell_units != sim.q - initial_q:
        raise ValueError("binned steps or net flow disagree with the complete episode")
    metrics = {
        "pnl": sim.wealth - info["liquidation_cost"] - initial_wealth,
        "rms_inventory": np.sqrt(inv_sq / params.T),
        "fill_ratio": (buy_units + sell_units) / orders if orders else np.nan,
        "terminal_inv": abs(sim.q), "liquidation_cost": info["liquidation_cost"],
        "penalized_return": total_reward,
    }
    return counts, metrics


def replay_policy(policy, params, archived, baseline_paths, *, is_baseline=False):
    """Preserve market identity on the common evaluation-seed axis of every count table."""
    counts = np.empty((len(EVAL_SEEDS), len(BANDS), len(COUNT_FIELDS)), dtype=np.int64)
    metric_rows = []
    path = np.empty((params.T, 3))
    for i, seed in enumerate(EVAL_SEEDS):
        counts[i], metrics = replay_episode(policy, MarketSimulator(params, seed=seed), market_path=path)
        if is_baseline:
            baseline_paths[i] = path
        elif not np.array_equal(path, baseline_paths[i]):
            raise ValueError(f"market {seed}: replayed mid-price or incoming orders differ from fixed-spread")
        metric_rows.append(metrics)
    observed = pd.DataFrame(metric_rows, index=EVAL_SEEDS)
    np.testing.assert_allclose(observed.loc[:, list(METRICS)], archived.loc[EVAL_SEEDS, list(METRICS)],
                               atol=1e-10, rtol=0, equal_nan=True, err_msg="replay differs from archived episodes")
    return counts


def flow_rows(method, samples):
    """Summarize a model x market x inventory band x count array."""
    rows = []
    for band, (low, high) in enumerate(BANDS):
        visits = samples[:, :, band, 0] > 0
        steps, zero, bought, sold = samples[:, :, band, :].sum(axis=(0, 1))
        net = bought - sold
        rows.append({
            "strategy": method, "inventory_bin": str(low) if low == high else f"{low}..{high}",
            "q_min": low, "q_max": high, "steps": steps, "markets": visits.any(axis=0).sum(),
            "models": visits.any(axis=1).sum(), "zero_fill_steps": zero,
            "buy_units": bought, "sell_units": sold, "net_buy_units": net,
            "buy_per_100_steps": 100 * bought / steps if steps else np.nan,
            "sell_per_100_steps": 100 * sold / steps if steps else np.nan,
            "net_buy_per_100_steps": 100 * net / steps if steps else np.nan,
        })
    return rows


def summarize_flow(records):
    by_inventory, by_seed = [], []
    for method, policies in records.items():
        by_inventory.extend(flow_rows(method, np.stack(list(policies.values()))))
        for seed, samples in policies.items():
            for row in flow_rows(method, samples[None, ...]):
                by_seed.append({"training_market_seed": seed, **row})
    return pd.DataFrame(by_inventory), pd.DataFrame(by_seed).astype({"training_market_seed": "Int64"})


def analyze(archive: Path):
    expected_index = pd.MultiIndex.from_product([["fixed_spread", *METHODS], EVAL_SEEDS],
                                                names=["strategy", "eval_seed"])
    records = {key: {} for key in ("fixed_spread", *METHODS)}
    baseline = None
    reference_params = None
    with ZipFile(archive) as bundle:
        final = {}
        for name in bundle.namelist():
            path = PurePosixPath(name)
            if len(path.parts) != 3 or path.parts[0] != "final" or path.name != "manifest.json":
                continue
            manifest = json.loads(bundle.read(name))
            seed = manifest["training_market_seed"]
            if seed in final or manifest["training_agent_seed"] != seed + 1:
                raise ValueError(f"{name}: duplicate or inconsistent formal training seeds")
            if (set(manifest["methods"]) != set(METHODS) or len(manifest["settings"]) != 1
                    or manifest["fixed_spread_distance_ticks"] != 2):
                raise ValueError(f"{name}: unexpected formal methods, market settings, or baseline")
            panel = (manifest["eval_seed_start"], manifest["eval_seed_stop_exclusive"],
                     manifest["evaluation_episodes_per_strategy"])
            if panel != (EVAL_SEEDS.start, EVAL_SEEDS.stop, len(EVAL_SEEDS)):
                raise ValueError(f"{name}: unexpected held-out market panel")
            final[seed] = (path.parent, manifest["settings"][0])
        if set(final) != set(TRAIN_SEEDS):
            raise ValueError("expected eight matched formal training seeds, 101 to 801 in steps of 100")

        for seed in TRAIN_SEEDS:
            parent, setting = final[seed]
            params = SimulatorParams(**setting["market"])
            if params.q_max != 20 or params.T != 200:
                raise ValueError(f"{parent}: expected a 20-unit cap and 200-step formal market")
            if reference_params is None:
                reference_params = params
            elif params != reference_params:
                raise ValueError(f"{parent}: market configuration differs across training runs")
            folder = parent / setting["directory"]
            table = pd.read_csv(BytesIO(bundle.read(str(folder / "episodes.csv")))).set_index(["strategy", "eval_seed"])
            if not table.index.is_unique or not table.index.sort_values().equals(expected_index.sort_values()):
                raise ValueError(f"{parent}: expected one episode row per strategy and held-out market seed")
            fixed = table.loc["fixed_spread", list(METRICS)].sort_index()
            if baseline is None:
                baseline_paths = np.empty((len(EVAL_SEEDS), params.T, 3))
                records["fixed_spread"][None] = replay_policy(FixedSpreadBaseline(2), params, fixed,
                                                             baseline_paths, is_baseline=True)
                baseline = fixed
            elif not baseline.equals(fixed):
                raise ValueError(f"{parent}: fixed-spread archive differs on the shared markets")
            for method, cls in METHODS.items():
                checkpoint = folder / setting["agents"][method]["checkpoint"]
                agent = cls.load(BytesIO(bundle.read(str(checkpoint))))
                if (agent.method, agent.q_max, agent.T) != (method, params.q_max, params.T):
                    raise ValueError(f"{checkpoint}: policy disagrees with the manifest")
                records[method][seed] = replay_policy(agent, params, table.loc[method], baseline_paths)
    return summarize_flow(records)


def main():
    from plot_inventory_flow import plot_inventory_flow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="DQN study ZIP containing final run checkpoints")
    parser.add_argument("--out", type=Path, required=True, help="output directory for the flow tables and figure")
    args = parser.parse_args()
    by_inventory, by_seed = analyze(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    by_inventory.to_csv(args.out / "flow_by_inventory.csv", index=False)
    by_seed.to_csv(args.out / "flow_by_seed.csv", index=False)
    plot_inventory_flow(by_inventory, args.out / "inventory_flow.png")
    print(f"Validated 17 policies on {len(EVAL_SEEDS):,} archived markets and wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()

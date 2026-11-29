"""Train the PPO extension and replay saved policies alongside the original DQN milestone."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from analyze_inventory_flow import TRAIN_SEEDS, replay_episode
from compare_runs import METRICS, summarize_contrast
from market_making.baselines import FixedSpreadBaseline
from market_making.dqn import DQNAgent
from market_making.evaluation import summarize
from market_making.simulator import MarketSimulator, SimulatorParams


ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "experiments" / "ppo"
ARCHIVE = STUDY / "models.zip"
DQN_ARCHIVE = ROOT / "experiments" / "dqn" / "runs.zip"
METHODS = ("ppo_discrete", "ppo_continuous")
CONTRASTS = (("ppo_continuous", "ppo_discrete"), ("ppo_discrete", "dqn"),
             ("ppo_continuous", "fixed_spread"), ("ppo_discrete", "fixed_spread"))


def source_hashes():
    paths = [Path(__file__), ROOT / "compare_runs.py", ROOT / "analyze_inventory_flow.py",
             *(ROOT / "market_making").glob("*.py")]
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def finished_jobs(function, tasks, workers):
    if workers == 1:
        yield from map(function, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(function, task) for task in tasks]):
                yield future.result()


def train_one(task):
    from market_making.ppo import PPOAgent
    method, seed, episodes, n_envs = task
    params = SimulatorParams()
    agent = PPOAgent(method, params.q_max, params.T, seed=seed + 1)
    returns = agent.train(params, episodes, market_seed=seed, n_envs=n_envs)
    if (len(returns) != episodes or not np.isfinite(returns).all() or agent.episodes_seen != episodes
            or agent.steps_seen != episodes * params.T):
        raise ValueError("PPO training did not complete the requested finite episode budget")
    buf = BytesIO()
    agent.save(buf)
    checkpoint = buf.getvalue()
    reloaded = PPOAgent.load(BytesIO(checkpoint))
    for q, t in ((-10, 1), (0, 100), (1, 75), (10, 199)):
        np.testing.assert_array_equal(agent.act(q, params.q_max, t, params.T),
                                      reloaded.act(q, params.q_max, t, params.T))
    record = {"method": method, "training_seed": seed, "agent_seed": seed + 1, "config": agent.config,
              "steps_seen": agent.steps_seen, "episodes_seen": agent.episodes_seen,
              "rollout_updates": agent.rollout_updates, "gradient_updates": agent.gradient_updates,
              "sha256": sha256(checkpoint).hexdigest(), "path": f"seed-{seed}/{method}.npz"}
    return record, checkpoint, returns


def train(args):
    seeds = sorted(args.seeds)
    if len(seeds) != len(set(seeds)) or min(seeds) < 0:
        raise ValueError("training seeds must be unique nonnegative integers")
    jobs = [(method, seed, args.episodes, args.n_envs) for seed in seeds for method in METHODS]
    manifest = {"market": asdict(SimulatorParams()), "training_episodes": args.episodes,
                "n_envs": args.n_envs, "seeds": seeds, "numpy": np.__version__,
                "python": platform.python_version(), "source_sha256": source_hashes(), "policies": []}
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.archive.parent) as staging:
        tmp = Path(staging) / "models.zip"
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as bundle:
            for record, data, returns in finished_jobs(train_one, jobs, args.workers):
                bundle.writestr(record["path"], data)
                history = pd.Series(returns, index=pd.RangeIndex(1, len(returns) + 1, name="episode"),
                                    name="penalized_return")
                bundle.writestr(record["path"].replace(".npz", "_returns.csv"), history.to_csv())
                manifest["policies"].append(record)
                print(f"Saved {record['method']} seed {record['training_seed']}, {record['steps_seen']:,} steps",
                      flush=True)
            manifest["policies"].sort(key=lambda r: (r["training_seed"], r["method"]))
            bundle.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        tmp.replace(args.archive)


def replay_one(task):
    from market_making.ppo import PPOAgent
    method, seed, checkpoint, params, markets = task
    if method == "fixed_spread":
        agent = FixedSpreadBaseline(2)
    elif method == "dqn":
        agent = DQNAgent.load(BytesIO(checkpoint))
    else:
        agent = PPOAgent.load(BytesIO(checkpoint))
        if (agent.method, agent.q_max, agent.T) != (method, params.q_max, params.T):
            raise ValueError("incompatible PPO checkpoint")
    agent.act = cache(agent.act)
    path = np.empty((params.T, 3), dtype="<f8")
    digest = sha256()
    episodes = []
    for market_seed in markets:
        _, metrics = replay_episode(agent, MarketSimulator(params, market_seed), market_path=path)
        episodes.append({"strategy": method, "training_seed": seed, "eval_seed": market_seed, **metrics})
        digest.update(path.tobytes())
    quotes = []
    for q in (-10, -1, 0, 1, 10):
        bid, ask = agent.act(q, params.q_max, params.T // 2, params.T)
        quotes.append({"strategy": method, "training_seed": seed, "inventory": q, "elapsed_step": params.T // 2,
                       "bid_ticks": float(bid), "ask_ticks": float(ask)})
    return episodes, quotes, digest.hexdigest()


def results_tables(episodes):
    by_fit = {}
    rows = []
    for (method, seed), group in episodes.groupby(["strategy", "training_seed"], dropna=False, sort=True):
        values = group.set_index("eval_seed").sort_index()[list(METRICS)]
        by_fit[method, seed if pd.notna(seed) else None] = values
        row = summarize({method: values}).loc[method]
        rows.append({"strategy": method, "training_seed": seed, **{key: row[key] for key in (*METRICS, "pnl_sharpe")}})
    fits = pd.DataFrame(rows).astype({"training_seed": "Int64"})
    groups = fits.groupby("strategy")
    means = groups[[*METRICS, "pnl_sharpe"]].mean()
    means["n_policies"] = groups.size()
    means["n_markets"] = episodes.eval_seed.nunique()
    contrasts = []
    seeds = sorted(fits.training_seed.dropna().unique())
    for method, reference in CONTRASTS:
        for metric in ("pnl", "rms_inventory", "penalized_return"):
            differences = [by_fit[method, s][metric] - by_fit[reference, None if reference == "fixed_spread" else s][metric]
                           for s in seeds]
            delta = np.stack(differences)
            if not np.isfinite(delta).all():
                raise ValueError("incomplete paired market panel")
            contrasts.append({"strategy": method, "reference": reference, "metric": metric,
                              **summarize_contrast(delta)})
    return fits, means.reset_index(), pd.DataFrame(contrasts)


def evaluate(args):
    markets = range(args.eval_start, args.eval_start + args.eval_episodes)
    with ZipFile(args.archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        seeds = manifest["seeds"]
        if any(s in markets or s + 1 in markets for s in seeds):
            raise ValueError("training and evaluation seeds must be disjoint")
        params = SimulatorParams(**manifest["market"])
        tasks = [("fixed_spread", None, None, params, markets)]
        for item in manifest["policies"]:
            blob = bundle.read(item["path"])
            if sha256(blob).hexdigest() != item["sha256"]:
                raise ValueError("PPO checkpoint checksum mismatch")
            tasks.append((item["method"], item["training_seed"], blob, params, markets))
        actual = [(t[0], t[1]) for t in tasks[1:]]
        if sorted(actual) != sorted((m, s) for s in seeds for m in METHODS):
            raise ValueError("incomplete PPO checkpoints")

    available = set(TRAIN_SEEDS)
    if not set(seeds) <= available:
        raise ValueError("DQN comparison needs matched training seeds: 101, 201, ..., 801")
    original_rows = []
    with ZipFile(DQN_ARCHIVE) as original:
        for s in seeds:
            folder = f"final/run-seed-{s}"
            meta = json.loads(original.read(f"{folder}/manifest.json"))
            setting, = meta["settings"]
            if (meta["training_market_seed"], setting["market"]) != (s, asdict(params)):
                raise ValueError("DQN archive and PPO settings disagree")
            prefix = f"{folder}/{setting['directory']}"
            blob = original.read(f"{prefix}/{setting['agents']['dqn']['checkpoint']}")
            tasks.append(("dqn", s, blob, params, markets))
            archived = pd.read_csv(BytesIO(original.read(f"{prefix}/episodes.csv")))
            ref = archived.loc[archived.strategy.eq("dqn") & archived.eval_seed.isin(markets)].copy()
            ref["training_seed"] = s
            original_rows.append(ref)
            if s == seeds[0]:
                ref = archived.loc[archived.strategy.eq("fixed_spread") & archived.eval_seed.isin(markets)].copy()
                ref["training_seed"] = pd.NA
                original_rows.append(ref)
    records, quotes, digests = [], [], set()
    for rows, policy_quotes, digest in finished_jobs(replay_one, tasks, args.workers):
        records.extend(rows)
        quotes.extend(policy_quotes)
        digests.add(digest)
    if len(digests) != 1:
        raise ValueError("mid-price or incoming order paths diverged between policies")
    keys = ["strategy", "training_seed", "eval_seed"]
    episodes = pd.DataFrame(records).astype({"training_seed": "Int64"}).sort_values(keys)
    if len(episodes) != len(markets) * len(tasks) or episodes.duplicated(keys).any():
        raise ValueError("unexpected number of policy-market episodes")
    reference = pd.concat(original_rows).astype({"training_seed": "Int64"})
    if len(reference):
        verified = reference.merge(episodes, on=keys, how="left", validate="one_to_one", suffixes=("_old", ""))
        np.testing.assert_allclose(verified[list(METRICS)], verified[[f"{c}_old" for c in METRICS]], rtol=0, atol=1e-10)
    fits, means, contrasts = results_tables(episodes)
    args.out.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(args.out / "episodes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    for name, frame in (("per_seed", fits), ("strategy_means", means), ("paired_differences", contrasts),
                        ("midpoint_quotes", pd.DataFrame(quotes).astype({"training_seed": "Int64"}).sort_values(
                            ["strategy", "training_seed", "inventory"]))):
        frame.to_csv(args.out / f"{name}.csv", index=False)
    audit = {"n_policy_market_episodes": len(episodes), "eval_seed_start": markets.start,
             "eval_seed_stop_exclusive": markets.stop, "checked_archived_reference_episodes": len(reference),
             "midprice_and_arrivals_sha256": digests.pop(), "ppo_archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
             "dqn_archive_sha256": sha256(DQN_ARCHIVE.read_bytes()).hexdigest(), "source_sha256": source_hashes()}
    (args.out / "evaluation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(means.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    fit = cmds.add_parser("train")
    fit.add_argument("--archive", type=Path, required=True, help="destination ZIP for checkpoints and training history")
    fit.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS), choices=list(TRAIN_SEEDS))
    fit.add_argument("--episodes", type=int, default=5000)
    fit.add_argument("--n-envs", type=int, default=32)
    score = cmds.add_parser("evaluate")
    score.add_argument("--archive", type=Path, default=ARCHIVE)
    score.add_argument("--eval-start", type=int, default=4_000_000)
    score.add_argument("--eval-episodes", type=int, default=1000)
    score.add_argument("--out", type=Path, default=Path("results/ppo-replay"))
    for cmd in (fit, score):
        cmd.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "train" and min(args.episodes, args.n_envs) < 1:
        parser.error("episode and environment counts must be positive")
    if args.command == "evaluate" and (args.eval_episodes < 1 or args.eval_start < 0):
        parser.error("evaluation needs a positive episode count and nonnegative seeds")
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()

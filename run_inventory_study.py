"""Replay the five frozen strategies on the symmetric held-out market panel."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analyze_inventory_flow import TRAIN_SEEDS, replay_episode
from market_making.agents import TabularAgent
from market_making.baselines import FixedSpreadBaseline, InventoryThresholdBaseline
from market_making.dqn import DQNAgent
from market_making.simulator import MarketSimulator, SimulatorParams
from study_threshold import DEVELOPMENT_SEEDS


ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "experiments/inventory_study"
TEST_SEEDS = range(6_000_000, 6_001_000)
LEARNERS = ("q_learning", "sarsa", "dqn")


def chosen_threshold(table: pd.DataFrame) -> int:
    candidates = table.sort_values("threshold").reset_index(drop=True)
    if (candidates.threshold.tolist() != list(range(1, 21))
            or not candidates.n_eval_seeds.eq(len(DEVELOPMENT_SEEDS)).all()
            or not candidates.eval_seed_start.eq(DEVELOPMENT_SEEDS.start).all()
            or not candidates.eval_seed_stop_exclusive.eq(DEVELOPMENT_SEEDS.stop).all()
            or not candidates.zeta.eq(0.1).all()
            or not np.isfinite(candidates.mean_penalized_return).all()):
        raise ValueError("threshold selection requires all 20 candidates on the separate development panel")
    winner = int(candidates.loc[candidates.mean_penalized_return.idxmax(), "threshold"])
    if not candidates.selected.equals(candidates.threshold.eq(winner)):
        raise ValueError("selected threshold disagrees with the development scores")
    return winner


def load_checkpoints() -> dict:
    """Read all 24 formal checkpoints from the two original training archives."""
    checkpoints = {}
    sources = (("default_market", "", ("q_learning", "sarsa")), ("dqn", "final", ("dqn",)))
    for study, prefix, methods in sources:
        with ZipFile(ROOT / "experiments" / study / "runs.zip") as bundle:
            for seed in TRAIN_SEEDS:
                run = PurePosixPath(prefix, f"run-seed-{seed}")
                manifest = json.loads(bundle.read(str(run / "manifest.json")))
                setting, = manifest["settings"]
                if (manifest["training_market_seed"] != seed or manifest["training_agent_seed"] != seed + 1
                        or manifest["training_episodes_per_method"] != 5000
                        or setting["market"] != asdict(SimulatorParams())):
                    raise ValueError(f"unexpected formal training configuration in {study}/{run}")
                for method in methods:
                    member = run / setting["directory"] / setting["agents"][method]["checkpoint"]
                    checkpoints[method, seed] = bundle.read(str(member))
    return checkpoints


def replay_policy(task, seeds=TEST_SEEDS):
    method, train_seed, checkpoint, threshold = task
    params = SimulatorParams()
    if method == "fixed_spread":
        policy = FixedSpreadBaseline(2)
    elif method == "inventory_threshold":
        policy = InventoryThresholdBaseline(threshold)
    else:
        cls = DQNAgent if method == "dqn" else TabularAgent
        policy = cls.load(BytesIO(checkpoint))
        if (policy.method, policy.q_max, policy.T) != (method, params.q_max, params.T):
            raise ValueError("checkpoint does not match its policy label or evaluation market")
    # Greedy quotes depend only on pre-trade inventory and time; cache per frozen policy.
    policy.act = cache(policy.act)
    path = np.empty((params.T, 3), dtype="<f8")
    market_hash = sha256()
    rows = []
    for seed in seeds:
        _, metrics = replay_episode(policy, MarketSimulator(params, seed), market_path=path)
        market_hash.update(path.tobytes())
        rows.append({"regime": "symmetric", "train_zeta": params.zeta, "strategy": method,
                     "training_seed": train_seed, "eval_seed": seed, **metrics})
    return rows, market_hash.hexdigest()


def run_comparison(threshold_table: Path, output: Path, workers: int) -> None:
    table_bytes = threshold_table.read_bytes()
    threshold = chosen_threshold(pd.read_csv(BytesIO(table_bytes)))
    checkpoints = load_checkpoints()
    tasks = [(method, None, None, threshold) for method in ("fixed_spread", "inventory_threshold")]
    tasks.extend((method, seed, checkpoints[method, seed], threshold)
                 for method in LEARNERS for seed in TRAIN_SEEDS)

    if workers == 1:
        results = list(map(replay_policy, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(replay_policy, tasks))
    digests = {digest for _, digest in results}
    if len(digests) != 1:
        raise ValueError("mid-price or incoming order path differs between policies")
    records = [row for rows, _ in results for row in rows]
    episodes = pd.DataFrame(records).astype({"training_seed": "Int64"})

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        csv = staging / "episodes.csv.gz"
        episodes.to_csv(csv, index=False, compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
        manifest = {
            "regime": "symmetric", "market_defaults": asdict(SimulatorParams()),
            "trained_policy_seeds": list(TRAIN_SEEDS), "eval_seed_start": TEST_SEEDS.start,
            "eval_seed_stop_exclusive": TEST_SEEDS.stop, "selected_threshold": threshold,
            "threshold_table_sha256": sha256(table_bytes).hexdigest(),
            "policy_market_episodes": len(episodes), "midprice_and_arrivals_sha256": digests.pop(),
            "checkpoint_sha256": {f"0.1/{method}/{seed}": sha256(data).hexdigest()
                                  for (method, seed), data in sorted(checkpoints.items())},
            "episodes_sha256": sha256(csv.read_bytes()).hexdigest(),
        }
        manifest_path = staging / "evaluation.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        csv.replace(output / csv.name)
        manifest_path.replace(output / manifest_path.name)
    print(f"Verified the common market paths and saved {len(episodes):,} policy-market episodes to {output}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for episodes.csv.gz and evaluation.json")
    parser.add_argument("--threshold-table", type=Path, default=STUDY / "threshold_validation.csv")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run_comparison(args.threshold_table, args.out, args.workers)


if __name__ == "__main__":
    main()

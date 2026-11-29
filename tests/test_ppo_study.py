"""Replay representative held-out episodes from each archived PPO checkpoint."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from market_making.evaluation import run_episode
from market_making.ppo import PPOAgent
from market_making.simulator import SimulatorParams
from run_ppo_study import ARCHIVE, DQN_ARCHIVE, METHODS, STUDY, TRAIN_SEEDS


def test_saved_ppo_models_reproduce_the_published_episodes():
    audit = json.loads((STUDY / "evaluation.json").read_text())
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == audit["ppo_archive_sha256"]
    assert sha256(DQN_ARCHIVE.read_bytes()).hexdigest() == audit["dqn_archive_sha256"]
    markets = range(audit["eval_seed_start"], audit["eval_seed_stop_exclusive"])
    assert markets == range(4_000_000, 4_001_000)
    episodes = pd.read_csv(STUDY / "episodes.csv.gz").set_index(["strategy", "training_seed", "eval_seed"])
    assert episodes.index.is_unique
    assert len(episodes) == audit["n_policy_market_episodes"] == 25_000

    with ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["seeds"] == list(TRAIN_SEEDS)
        pairs = [(r["method"], r["training_seed"]) for r in manifest["policies"]]
        assert sorted(pairs) == sorted((method, seed) for method in METHODS for seed in TRAIN_SEEDS)
        params = SimulatorParams(**manifest["market"])
        for record in manifest["policies"]:
            checkpoint = archive.read(record["path"])
            assert sha256(checkpoint).hexdigest() == record["sha256"]
            policy = PPOAgent.load(BytesIO(checkpoint))
            assert policy.method == record["method"]
            for market in (markets[0], markets[-1]):
                actual = run_episode(policy, params, market)
                row = episodes.loc[(policy.method, record["training_seed"], market), list(actual)]
                np.testing.assert_allclose(list(actual.values()), row, rtol=0, atol=1e-10)

"""Check all five frozen strategies against the original episode evaluator."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest

import run_inventory_study as study
from market_making.agents import TabularAgent
from market_making.baselines import FixedSpreadBaseline, InventoryThresholdBaseline
from market_making.dqn import DQNAgent
from market_making.evaluation import run_episode
from market_making.simulator import MarketSimulator, SimulatorParams


def fixed_market_digest(params, seeds):
    digest = sha256()
    for seed in seeds:
        sim = MarketSimulator(params, seed)
        path = []
        for _ in range(params.T):
            _, _, _, info = sim.step(2, 2)
            path.append((sim.S, info["n_buy"], info["n_sell"]))
        digest.update(np.asarray(path, dtype="<f8").tobytes())
    return digest.hexdigest()


def test_replay_reproduces_original_evaluator_and_market_paths():
    checkpoints = study.load_checkpoints()
    assert set(checkpoints) == {(m, s) for m in ("q_learning", "sarsa", "dqn")
                                for s in range(101, 802, 100)}
    seeds = [6_000_000, 6_000_999]
    params = SimulatorParams()
    expected_digest = fixed_market_digest(params, seeds)
    policies = {"fixed_spread": FixedSpreadBaseline(2), "inventory_threshold": InventoryThresholdBaseline(2)}
    for method, cls in (("q_learning", TabularAgent), ("sarsa", TabularAgent), ("dqn", DQNAgent)):
        policies[method] = cls.load(BytesIO(checkpoints[method, 101]))
    for method, policy in policies.items():
        train_seed = 101 if method in study.LEARNERS else None
        task = (method, train_seed, checkpoints.get((method, train_seed)), 2)
        rows, digest = study.replay_policy(task, seeds)
        assert digest == expected_digest
        assert [row["eval_seed"] for row in rows] == seeds
        for row, seed in zip(rows, seeds, strict=True):
            assert (row["regime"], row["train_zeta"], row["strategy"], row["training_seed"]) == (
                "symmetric", 0.1, method, train_seed)
            expected = run_episode(policy, params, seed)
            assert {name: row[name] for name in expected} == expected


def test_selection_table_checks_development_panel_and_marked_winner():
    table = pd.read_csv(study.STUDY / "threshold_validation.csv")
    assert study.chosen_threshold(table.iloc[::-1]) == 2
    wrong_panel = table.copy()
    wrong_panel.loc[0, "eval_seed_start"] = study.TEST_SEEDS.start
    with pytest.raises(ValueError, match="development"):
        study.chosen_threshold(wrong_panel)
    with pytest.raises(ValueError, match="selected threshold"):
        study.chosen_threshold(table.assign(selected=False))


def test_published_replay_matches_its_inputs_and_episode_file():
    manifest = json.loads((study.STUDY / "evaluation.json").read_text())
    checkpoints = study.load_checkpoints()
    assert manifest["checkpoint_sha256"] == {
        f"0.1/{method}/{seed}": sha256(data).hexdigest()
        for (method, seed), data in checkpoints.items()
    }
    assert manifest["episodes_sha256"] == sha256((study.STUDY / "episodes.csv.gz").read_bytes()).hexdigest()
    table = (study.STUDY / "threshold_validation.csv").read_bytes()
    assert manifest["threshold_table_sha256"] == sha256(table).hexdigest()
    assert manifest["selected_threshold"] == study.chosen_threshold(pd.read_csv(BytesIO(table)))
    assert (manifest["eval_seed_start"], manifest["eval_seed_stop_exclusive"]) == (
        study.TEST_SEEDS.start, study.TEST_SEEDS.stop)
    assert manifest["policy_market_episodes"] == (2 + len(checkpoints)) * len(study.TEST_SEEDS)

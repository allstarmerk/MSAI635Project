"""Exercise the experiment command and independently replay its saved policies."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from market_making.agents import TabularAgent
from market_making.baselines import FixedSpreadBaseline
from market_making.dqn import DQNAgent
from market_making.evaluation import evaluate_policy
from market_making.simulator import SimulatorParams


def test_experiment_reproduces_saved_results(tmp_path):
    runner = Path(__file__).resolve().parents[1] / "run_experiment.py"
    out = tmp_path / "runs"
    command = [sys.executable, str(runner), "--out", str(out), "--seed", "17",
               "--episodes", "2", "--eval-episodes", "2", "--methods", "q_learning", "sarsa", "dqn"]
    env = dict(os.environ, MPLCONFIGDIR=str(tmp_path / "mplconfig"))
    runs = []
    for _ in range(2):
        subprocess.run(command, check=True, cwd=tmp_path, env=env)
        new_runs = set(out.glob("run-*")).difference(runs)
        assert len(new_runs) == 1
        run = new_runs.pop()
        manifest = json.loads((run / "manifest.json").read_text())
        assert manifest["methods"] == ["q_learning", "sarsa", "dqn"]
        assert manifest["eval_seed_start"] == 1_000_000
        assert manifest["eval_seed_stop_exclusive"] == 1_000_002
        runs.append(run)

    first, second = [run / "zeta-0.1" for run in runs]
    tables = {}
    for name in ("training_returns", "episodes", "summary"):
        tables[name] = pd.read_csv(first / f"{name}.csv")
        pd.testing.assert_frame_equal(tables[name], pd.read_csv(second / f"{name}.csv"),
                                      check_exact=True)

    methods = ("q_learning", "sarsa", "dqn")
    params = SimulatorParams()
    training = tables["training_returns"].set_index(["method", "episode"])
    assert training.index.is_unique
    assert training.groupby(level="method").size().to_dict() == dict.fromkeys(methods, 2)
    assert np.isfinite(training["penalized_return"]).all()

    policies = {"fixed_spread": FixedSpreadBaseline(2)}
    for method in methods:
        for setting in (first, second):
            assert (setting / f"{method}.png").stat().st_size > 0
        assert (out / f"policy_{method}_zeta0.1.png").read_bytes() == (second / f"{method}.png").read_bytes()
        if method != "dqn":
            assert (out / f"qtable_{method}_zeta0.1.npz").read_bytes() == (second / f"{method}.npz").read_bytes()
        loader = DQNAgent if method == "dqn" else TabularAgent
        agent = loader.load(first / f"{method}.npz")
        repeat = loader.load(second / f"{method}.npz")
        assert agent.method == method
        if method == "dqn":
            assert agent.state_visits.sum() == 2 * params.T
            states = np.array([[-1.0, 1.0], [0.0, 0.5], [1.0, 0.0]])
            np.testing.assert_array_equal(agent.q_values(states), repeat.q_values(states))
        else:
            assert agent.visits.sum() == 2 * params.T
            np.testing.assert_array_equal(agent.Q, repeat.Q)
            np.testing.assert_array_equal(agent.visits, repeat.visits)
        policies[method] = agent

    episodes = tables["episodes"].set_index(["strategy", "eval_seed"])
    summary = tables["summary"].set_index("strategy")
    assert episodes.index.is_unique and summary.index.is_unique
    assert set(episodes.index.get_level_values("strategy")) == set(summary.index) == set(policies)
    seeds = episodes.loc["fixed_spread"].index
    assert seeds.tolist() == [1_000_000, 1_000_001]
    for strategy, policy in policies.items():
        metrics = episodes.loc[strategy].sort_index()
        replay = evaluate_policy(policy, params, sorted(seeds))
        pd.testing.assert_frame_equal(metrics[replay.columns], replay)
        for metric in replay.columns:
            np.testing.assert_allclose(summary.loc[strategy, metric], replay[metric].mean())
            np.testing.assert_allclose(summary.loc[strategy, f"{metric}_se"], replay[metric].sem())

    risk_penalty = params.T * params.zeta * (episodes["rms_inventory"] / params.q_max) ** 2
    np.testing.assert_allclose(episodes["penalized_return"], episodes["pnl"] - risk_penalty)


def test_penalty_sweep_publishes_flat_reports(tmp_path, monkeypatch):
    # Exercise the original CLI with both tabular methods and an explicit, one-market panel.
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    import run_experiment

    out = tmp_path / "sweep"
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--out", str(out), "--zeta", "0", "0.2",
                        "--episodes", "1", "--eval-episodes", "1", "--eval-seed-start", "73"])
    run_experiment.main()
    run, = out.glob("run-*")
    settings = json.loads((run / "manifest.json").read_text())["settings"]
    assert [setting["market"]["zeta"] for setting in settings] == [0.0, 0.2]

    for name in ("learning_curves.png", "tradeoff.png"):
        image = (out / name).read_bytes()
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        assert image == (run / name).read_bytes()

    for name, keys in (("summary.csv", ["zeta", "strategy"]),
                       ("episodes.csv", ["zeta", "strategy", "eval_seed"])):
        assert (out / name).read_bytes() == (run / name).read_bytes()
        actual = pd.read_csv(out / name).set_index(keys).sort_index()
        expected = []
        for setting in settings:
            frame = pd.read_csv(run / setting["directory"] / name)
            frame["zeta"] = setting["market"]["zeta"]
            frame["strategy"] = frame["strategy"].replace({"fixed_spread": "fixed_spread_2"})
            expected.append(frame)
        wanted = pd.concat(expected).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(actual.sort_index(axis=1), wanted.sort_index(axis=1))
        assert set(actual.index.get_level_values("strategy")) == {"fixed_spread_2", "q_learning", "sarsa"}
        if name == "episodes.csv":
            assert set(actual.index.get_level_values("eval_seed")) == {73}


def test_shared_eval_seeds_across_training_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mplconfig"))
    import run_experiment

    received = []
    def capture_setting(directory, params, args, eval_seeds):
        assert tuple(args.methods) == ("q_learning", "sarsa")
        received.append((args.seed, list(eval_seeds)))
        return {}

    monkeypatch.setattr(run_experiment, "run_setting", capture_setting)
    monkeypatch.setattr(run_experiment, "write_reports", lambda staging, settings, args: {})
    for seed in (7, 19):
        monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--seed", str(seed),
                            "--eval-seed-start", "0", "--eval-episodes", "2", "--out", str(tmp_path)])
        run_experiment.main()
    assert received == [(7, [0, 1]), (19, [0, 1])]

    for start in (-1, 6, 8):  # negative, overlaps market seed 7, overlaps agent seed 8
        out = tmp_path / "invalid"
        monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--seed", "7",
                            "--eval-seed-start", str(start), "--eval-episodes", "2", "--out", str(out)])
        with pytest.raises(SystemExit) as exc:
            run_experiment.main()
        assert exc.value.code == 2
        assert not out.exists()

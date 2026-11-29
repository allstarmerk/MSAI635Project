"""Check the crossed training-seed/market-seed comparison on known episode tables."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from compare_runs import compare_runs
from market_making.simulator import SimulatorParams


@pytest.fixture
def runs(tmp_path):
    methods = ["q_learning", "sarsa"]
    params = SimulatorParams()
    agents = {
        method: {"checkpoint": f"{method}.npz", "gamma": 1.0, "lr_min": 0.01,
                 "lr_power": 0.6, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.5}
        for method in methods
    }
    agents["dqn"] = {"checkpoint": "dqn.npz", "gamma": 1.0, "hidden_dim": 16}
    methods.append("dqn")
    run_dirs = []
    for run_index, seed in enumerate((3, 17)):
        directory = tmp_path / f"run-{seed}"
        setting = directory / "zeta-0.1"
        setting.mkdir(parents=True)
        manifest = {
            "source": {"git_commit": "a" * 40, "sha256": {"run_experiment.py": "a" * 64}},
            "python": "3.11.2", "dependencies": {"numpy": "2.4.6", "pandas": "3.1.1",
                                                  "gymnasium": "1.4.0", "matplotlib": "3.11.2"},
            "methods": methods, "training_episodes_per_method": 1, "time_bins": 10,
            "training_market_seed": seed, "training_agent_seed": seed + 1,
            "evaluation_episodes_per_strategy": 3, "eval_seed_start": 100,
            "eval_seed_stop_exclusive": 103, "evaluation_ties": "first maximum in ACTIONS order",
            "fixed_spread_distance_ticks": 2,
            "settings": [{"directory": setting.name, "market": asdict(params), "agents": agents}],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        rows = []
        for market, base_pnl in enumerate((3.0, 1.0, 2.0)):
            # The Q-learning delta has additive row and column effects.
            pnls = {"fixed_spread": base_pnl, "q_learning": base_pnl + 2 * run_index + market - 1,
                    "sarsa": base_pnl + 0.5, "dqn": 0.1 if run_index == 0 else 2 * base_pnl}
            for strategy, pnl in pnls.items():
                rows.append({"strategy": strategy, "eval_seed": 100 + market, "pnl": pnl,
                             "rms_inventory": 2.0, "fill_ratio": 0.4 if market < 2 else np.nan,
                             "terminal_inv": 1.0, "liquidation_cost": params.c,
                             "penalized_return": pnl - params.T * params.zeta * (2 / params.q_max) ** 2})
        pd.DataFrame(rows).to_csv(setting / "episodes.csv", index=False)
        run_dirs.append(directory)
    return run_dirs


def test_comparison_separates_training_and_market_variation(tmp_path, runs):
    out = tmp_path / "comparison"
    with pytest.warns(UserWarning, match="fill_ratio uses 2/3"):
        compare_runs(runs, out)
    means = pd.read_csv(out / "strategy_means.csv").set_index("strategy")
    assert means.loc["fixed_spread", "n_policies"] == 1
    assert means.loc["fixed_spread", "n_eval_seeds"] == 3
    assert means.loc["fixed_spread", "pnl"] == pytest.approx(2.0)
    assert means.loc["q_learning", "n_policies"] == 2
    assert means.loc["q_learning", "pnl"] == pytest.approx(3.0)
    per_seed = pd.read_csv(out / "per_training_seed.csv")
    q_runs = per_seed[per_seed["strategy"] == "q_learning"].set_index("training_market_seed")
    assert q_runs["pnl"].to_dict() == {3: 2.0, 17: 4.0}
    np.testing.assert_allclose(q_runs.loc[[3, 17], "pnl_sharpe"], [2.0, 4.0])
    assert means.loc["q_learning", "pnl_sharpe"] == pytest.approx(3.0)
    assert means.loc["q_learning", "n_pnl_sharpe_policies"] == 2
    dqn = per_seed[per_seed["strategy"] == "dqn"].set_index("training_market_seed")
    assert pd.isna(dqn.loc[3, "pnl_sharpe"])
    assert dqn.loc[17, "pnl_sharpe"] == pytest.approx(2.0)
    assert means.loc["dqn", "pnl_sharpe"] == pytest.approx(2.0)
    assert means.loc["dqn", "n_pnl_sharpe_policies"] == 1

    contrasts = pd.read_csv(out / "contrasts.csv").set_index(["strategy", "metric"])
    q = contrasts.loc[("q_learning", "pnl")]
    assert q["n_training_seeds"] == 2 and q["n_eval_seeds"] == 3
    assert q["mean_delta"] == pytest.approx(1.0)
    assert q["training_sd"] == pytest.approx(np.sqrt(2.0))  # training means = [0, 2]
    assert q["market_se"] == pytest.approx(1 / np.sqrt(3.0))  # market means = [0, 1, 2]
    # Varying only one axis leaves every resampled mean in [0, 2].
    assert q["ci95_low"] < 0.0 and q["ci95_high"] > 2.0
    sarsa = contrasts.loc[("sarsa", "pnl")]
    np.testing.assert_allclose(sarsa[["mean_delta", "ci95_low", "ci95_high"]].to_numpy(dtype=float), 0.5)
    assert contrasts.loc[("q_learning", "fill_ratio"), "n_eval_seeds"] == 2
    assert "pnl_sharpe" not in contrasts.index.get_level_values("metric")
    assert not (out / "learned_contrasts.csv").exists()


def test_learned_contrast_pairs_training_and_market_seeds(tmp_path, runs):
    out = tmp_path / "comparison"
    with pytest.warns(UserWarning, match="fill_ratio uses 2/3"):
        compare_runs(runs[::-1], out, paired_reference="q_learning")
    contrasts = pd.read_csv(out / "learned_contrasts.csv")
    assert set(contrasts["reference_strategy"]) == {"q_learning"}
    assert contrasts.groupby("strategy")["metric"].nunique().to_dict() == {"sarsa": 6, "dqn": 6}
    pnl = contrasts.set_index(["strategy", "metric"]).loc[("dqn", "pnl")]
    # DQN - Q rows are [-1.9, -0.9, -2.9] and [2, -1, -1].
    assert pnl["mean_delta"] == pytest.approx(-0.95)
    assert pnl["training_sd"] == pytest.approx(1.9 / np.sqrt(2))
    assert pnl["market_se"] == pytest.approx(1 / np.sqrt(3))
    assert pnl["ci95_low"] < pnl["mean_delta"] < pnl["ci95_high"]
    with pytest.raises(ValueError, match="paired reference must be a trained method"):
        compare_runs(runs, out, paired_reference="fixed_spread")


def test_single_market_has_no_episode_pnl_ratio(tmp_path, runs):
    directory = runs[0]
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(evaluation_episodes_per_strategy=1, eval_seed_stop_exclusive=101)
    manifest_path.write_text(json.dumps(manifest))
    path = directory / "zeta-0.1" / "episodes.csv"
    episodes = pd.read_csv(path)
    episodes[episodes["eval_seed"] == 100].to_csv(path, index=False)
    out = tmp_path / "single-market"
    compare_runs([directory], out)
    summary = pd.read_csv(out / "strategy_means.csv")
    assert summary["pnl_sharpe"].isna().all()
    assert (summary["n_pnl_sharpe_policies"] == 0).all()


def test_comparison_rejects_duplicate_training_or_missing_market(tmp_path, runs):
    with pytest.raises(ValueError, match="overlapping training RNG seeds"):
        compare_runs([runs[0], runs[0]], tmp_path / "duplicate")
    path = runs[1] / "zeta-0.1" / "episodes.csv"
    episodes = pd.read_csv(path)
    episodes.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="one row per strategy and evaluation seed"):
        compare_runs(runs, tmp_path / "incomplete")

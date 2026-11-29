"""Check equal policy weights, paired uncertainty and the prescribed seed axes."""
import numpy as np
import pandas as pd
import pytest

import compare_runs
import summarize_inventory_study as study


TRAIN = [1, 7]
MARKETS = [20, 21, 22]


def episode_data():
    rows = []
    for offset, method in enumerate(study.BASELINES + study.LEARNERS):
        for seed in ([None] if method in study.BASELINES else TRAIN):
            for market in MARKETS:
                pnl = float(market - 20 + offset + (seed or 0))
                rows.append(dict(regime="symmetric", train_zeta=0.1, strategy=method,
                                 training_seed=seed, eval_seed=market, pnl=pnl, rms_inventory=0.0,
                                 terminal_inv=0.0, liquidation_cost=0.0, penalized_return=pnl,
                                 fill_ratio=np.nan if market == 22 and method == "sarsa" else 0.4))
    return pd.DataFrame(rows).sample(frac=1.0, random_state=635)


def test_summary_aligns_seeds_and_separates_fixed_policies(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "BOOTSTRAP_DRAWS", 200)
    monkeypatch.setattr(compare_runs, "BOOTSTRAP_DRAWS", 200)
    path = tmp_path / "episodes.csv.gz"
    episode_data().to_csv(path, index=False)
    panel = study.read_panel(path, TRAIN, MARKETS)
    per_seed, means = study.strategy_tables(panel, TRAIN)
    assert not per_seed.duplicated(["strategy", "training_seed"]).any()
    dqn = means.set_index("strategy").loc["dqn"]
    assert dqn["pnl"] == pytest.approx(9.0)
    assert dqn["pnl_std"] == pytest.approx(1.0)
    assert dqn["pnl_sharpe"] == pytest.approx(9.0)
    assert dqn["n_fill_ratio_seeds"] == 2
    contrasts = study.paired_differences(panel).set_index(["strategy", "reference_strategy", "metric"])
    assert len(contrasts) == 48
    for pair, expected in [(("sarsa", "dqn", "pnl"), -1.0),
                           (("inventory_threshold", "fixed_spread", "pnl"), 1.0)]:
        row = contrasts.loc[pair]
        np.testing.assert_allclose(row[["mean_delta", "ci95_low", "ci95_high"]].astype(float), expected)
    assert contrasts.loc[("inventory_threshold", "fixed_spread", "fill_ratio"), "n_training_seeds"] == 0
    assert contrasts.loc[("sarsa", "dqn", "fill_ratio"), "n_eval_seeds"] == 2


@pytest.mark.parametrize("drop_axis", ["market", "training seed", "one episode"])
def test_missing_seed_or_single_episode_rejected(tmp_path, drop_axis):
    frame = episode_data()
    if drop_axis == "market":
        frame = frame[frame.eval_seed != MARKETS[-1]]
    elif drop_axis == "training seed":
        frame = frame[frame.training_seed != TRAIN[-1]]
    else:
        frame = frame.iloc[:-1]
    path = tmp_path / "episodes.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="incomplete"):
        study.read_panel(path, TRAIN, MARKETS)


def test_duplicate_episode_rejected(tmp_path):
    frame = episode_data()
    path = tmp_path / "episodes.csv"
    pd.concat([frame, frame.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        study.read_panel(path, TRAIN, MARKETS)

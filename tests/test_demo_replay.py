"""Check the displayed quote events and end-of-episode metrics against the formal study."""
import csv
from io import TextIOWrapper
import json
from math import sqrt
from zipfile import ZipFile

import pytest

from demo.replay import ARCHIVE, build_episode, load_model
from market_making.simulator import MarketSimulator


@pytest.fixture(scope="module")
def saved_model():
    return load_model()


@pytest.mark.parametrize("market_seed", [4_000_000, 4_000_003])
def test_displayed_trace_matches_the_market_and_archived_results(saved_model, market_seed):
    model, params = saved_model
    trace = build_episode(model, params, market_seed)
    json.dumps(trace, allow_nan=False)
    frames = trace["frames"]
    assert (trace["seed"], trace["training_seed"]) == (market_seed, 101)
    assert len(frames) == trace["horizon"] == params.T
    assert trace["initial_mid"] == params.S0 and trace["tick_size"] == params.tick_size
    assert trace["inventory_limit"] == params.q_max

    reference = MarketSimulator(params, seed=market_seed)
    cash = {"dqn": 0.0, "fixed": 0.0}
    inventory = {"dqn": 0, "fixed": 0}
    for index, frame in enumerate(frames):
        assert frame["step"] == index + 1
        assert frame["mid_before"] == reference.S
        _, _, done, info = reference.step(2, 2)
        assert frame["mid_after"] == reference.S
        assert (frame["buy_orders"], frame["sell_orders"]) == (info["n_buy"], info["n_sell"])
        for label in inventory:
            side = frame[label]
            expected_quote = model.act(inventory[label], params.q_max, index, params.T) if label == "dqn" else (2, 2)
            assert (side["bid_ticks"], side["ask_ticks"]) == expected_quote
            assert side["inventory_before"] == inventory[label]
            assert side["bid"] == frame["mid_before"] - expected_quote[0] * params.tick_size
            assert side["ask"] == frame["mid_before"] + expected_quote[1] * params.tick_size
            assert 0 <= side["bought"] <= min(info["n_sell"], params.q_max - inventory[label])
            assert 0 <= side["sold"] <= min(info["n_buy"], params.q_max + inventory[label])
            inventory[label] += side["bought"] - side["sold"]
            cash[label] = cash[label] - side["bought"] * side["bid"] + side["sold"] * side["ask"]
            assert side["inventory"] == inventory[label]
            assert side["cash"] == cash[label]
            assert side["mtm_pnl"] == cash[label] + inventory[label] * reference.S
            charge = params.c * abs(inventory[label]) if done else 0.0
            assert side["liquidation_cost"] == charge
            assert side["pnl"] == side["mtm_pnl"] - charge

    if market_seed == 4_000_003:
        assert any(abs(f["fixed"]["inventory_before"]) == params.q_max for f in frames)
    with ZipFile(ARCHIVE) as archive:
        with archive.open("final/run-seed-101/zeta-0.1/episodes.csv") as raw:
            expected = {r["strategy"]: r for r in csv.DictReader(TextIOWrapper(raw))
                        if int(r["eval_seed"]) == market_seed}
    total_orders = sum(f["buy_orders"] + f["sell_orders"] for f in frames)
    for label, strategy in (("dqn", "dqn"), ("fixed", "fixed_spread")):
        last = frames[-1][label]
        inv_sq = sum(f[label]["inventory"] ** 2 for f in frames)
        fills = sum(f[label]["bought"] + f[label]["sold"] for f in frames)
        observed = {
            "pnl": last["pnl"], "rms_inventory": sqrt(inv_sq / params.T), "fill_ratio": fills / total_orders,
            "terminal_inv": abs(last["inventory"]), "liquidation_cost": last["liquidation_cost"],
            "penalized_return": last["pnl"] - params.zeta * inv_sq / params.q_max**2,
        }
        for name, value in observed.items():
            assert value == pytest.approx(float(expected[strategy][name]), abs=1e-10, rel=0.0)


def test_refuse_comparison_if_market_paths_diverge(saved_model, monkeypatch):
    step = MarketSimulator.step
    calls = 0

    def altered_step(sim, bid, ask):
        nonlocal calls
        result = step(sim, bid, ask)
        calls += 1
        if calls == 2:
            result[-1]["n_sell"] += 1
        return result

    monkeypatch.setattr(MarketSimulator, "step", altered_step)
    with pytest.raises(ValueError, match="prices or incoming orders diverged"):
        build_episode(*saved_model, market_seed=4_000_000)

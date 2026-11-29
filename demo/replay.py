"""Build a synchronized quote-and-fill trace from the archived DQN and fixed-spread rule."""
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from market_making.baselines import FixedSpreadBaseline
from market_making.dqn import DQNAgent
from market_making.simulator import MarketSimulator, SimulatorParams


TRAINING_SEED = 101
ARCHIVE = Path(__file__).resolve().parents[1] / "experiments" / "dqn" / "runs.zip"


def load_model() -> tuple[DQNAgent, SimulatorParams]:
    """Load the formal seed-101 checkpoint and its market parameters from one manifest."""
    run = PurePosixPath("final", f"run-seed-{TRAINING_SEED}")
    with ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read(str(run / "manifest.json")))
        setting, = manifest["settings"]
        params = SimulatorParams(**setting["market"])
        checkpoint = run / setting["directory"] / setting["agents"]["dqn"]["checkpoint"]
        model = DQNAgent.load(BytesIO(archive.read(str(checkpoint))))
    if (manifest["training_market_seed"], manifest["fixed_spread_distance_ticks"],
            model.q_max, model.T) != (TRAINING_SEED, 2, params.q_max, params.T):
        raise ValueError("The archived model and market configuration do not match the demo.")
    return model, params


def _take_step(policy, sim, initial_wealth):
    inventory_before, mid_before = sim.q, sim.S
    bid_ticks, ask_ticks = policy.act(inventory_before, sim.params.q_max, sim.t, sim.params.T)
    _, _, _, info = sim.step(bid_ticks, ask_ticks)
    market = (mid_before, sim.S, int(info["n_buy"]), int(info["n_sell"]))
    mtm_pnl = info["wealth"] - initial_wealth
    quote = {
        "bid": float(info["bid_price"]), "ask": float(info["ask_price"]),
        "bid_ticks": int(bid_ticks), "ask_ticks": int(ask_ticks),
        "bought": int(info["f_bid"]), "sold": int(info["f_ask"]),
        "inventory_before": int(inventory_before), "inventory": int(sim.q), "cash": float(sim.X),
        "mtm_pnl": float(mtm_pnl), "liquidation_cost": float(info["liquidation_cost"]),
        "pnl": float(mtm_pnl - info["liquidation_cost"]),
    }
    return market, quote


def build_episode(model: DQNAgent, params: SimulatorParams, market_seed: int) -> dict:
    """Run fresh copies of the scalar market in lockstep. Each frame is one completed quote.

    The maker posts its bid and ask around mid_before. Inventory and cash include both
    fills. Mark-to-market PnL values that inventory at mid_after. On the final frame
    inventory still shows the exposure being liquidated, and PnL includes the exit fee.
    """
    dqn_sim = MarketSimulator(params, seed=market_seed)
    fixed_sim = MarketSimulator(params, seed=market_seed)
    fixed = FixedSpreadBaseline(2)
    initial_wealth = dqn_sim.wealth
    frames = []
    for step in range(1, params.T + 1):
        market, dqn = _take_step(model, dqn_sim, initial_wealth)
        fixed_market, baseline = _take_step(fixed, fixed_sim, initial_wealth)
        if market != fixed_market:
            raise ValueError(f"Market seed {market_seed}, step {step}: prices or incoming orders diverged.")
        mid_before, mid_after, buy_orders, sell_orders = market
        frames.append({
            "step": step, "mid_before": float(mid_before), "mid_after": float(mid_after),
            "buy_orders": buy_orders, "sell_orders": sell_orders, "dqn": dqn, "fixed": baseline,
        })
    return {
        "seed": int(market_seed), "training_seed": TRAINING_SEED, "horizon": params.T,
        "tick_size": params.tick_size, "inventory_limit": params.q_max, "initial_mid": params.S0,
        "frames": frames,
    }

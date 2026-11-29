"""Select an inventory threshold on a separate, prespecified development panel."""
import argparse
from pathlib import Path

import pandas as pd

from market_making.baselines import InventoryThresholdBaseline
from market_making.evaluation import evaluate_policy
from market_making.simulator import SimulatorParams


DEVELOPMENT_SEEDS = range(5_000_000, 5_000_500)


def select_threshold() -> tuple[int, pd.DataFrame]:
    """Compare thresholds 1–20 by mean development return. Exact ties favor smaller thresholds."""
    params = SimulatorParams(zeta=0.1)
    rows = []
    for threshold in range(1, 21):
        scores = evaluate_policy(InventoryThresholdBaseline(threshold), params, DEVELOPMENT_SEEDS)
        rows.append({
            "threshold": threshold,
            "n_eval_seeds": len(scores),
            "eval_seed_start": DEVELOPMENT_SEEDS.start,
            "eval_seed_stop_exclusive": DEVELOPMENT_SEEDS.stop,
            "zeta": params.zeta,
            "mean_penalized_return": scores["penalized_return"].mean(),
        })
    table = pd.DataFrame(rows)
    # idxmax returns the first maximum. Candidates are in ascending threshold order.
    selected = int(table.loc[table["mean_penalized_return"].idxmax(), "threshold"])
    table["selected"] = table["threshold"] == selected
    return selected, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output CSV with all candidate means")
    args = parser.parse_args()
    threshold, table = select_threshold()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"Selected threshold {threshold} on {len(DEVELOPMENT_SEEDS)} development markets.")
